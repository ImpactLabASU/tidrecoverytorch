import numpy as np
import pandas as pd
import csv
import os
import pdb
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import warnings
from typing import Optional, Tuple, Union
from ncps.torch import LTC  # Official LTC implementation

# ----------------------------
# Setup
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
numID = 1

# ----------------------------
# Helpers
# ----------------------------
def cut_in_sequences(x, y, seq_len, inc=1):
    """
    Slice a long 1D/2D series into overlapping windows.
    Returns arrays stacked along axis=1 (=> time-major shape: [T, NumSeqs]).
    """
    sequences_x, sequences_y = [], []
    for s in range(0, x.shape[0] - seq_len, inc):
        start, end = s, s + seq_len
        sequences_x.append(x[start:end])
        sequences_y.append(y[start:end])
    return np.stack(sequences_x, axis=1), np.stack(sequences_y, axis=1)

# ----------------------------
# Custom Medical Loss Function
# ----------------------------
class Custom_CE_Loss(nn.Module):
    """
    Medical parameter estimation loss function for glucose dynamics.
    Implements complex 144-step glucose-insulin dynamics simulation.
    """
    def __init__(self, labels, logits, insulin, meal, basal, initIsc1, initIsc2, initIp, BW, u2ss, option):
        super().__init__()
        self.y_true2 = labels    # expected shape: [T, B, Nloop]
        self.y_pred2 = logits    # expected shape: [T, B, 11]
        self.y_ins = insulin / 5
        self.y_meal = meal / 5
        self.y_basal = basal 
        self.y_initIsc1 = initIsc1
        self.y_initIsc2 = initIsc2
        self.y_initIp = initIp
        self.BW = BW
        self.u2ss = u2ss
        self.option = option

    def lossF(self):
        """
        Simplified loss function using RMSE.
        """
        dev = self.y_pred2.device
        T, B, _ = self.y_pred2.shape

        # Extract predicted parameters (11 parameters with Ã‚Â±95% variation)
        maxChange = 200.0
        getp = lambda k: self.y_pred2[:,:,k]  # [T,B]
    
        # Convert normalized predictions to physical parameters
        kempt = (1 + (0.5 - getp(0)) * maxChange / 100.0) * 0.18
        kabs = (1 + (0.5 - getp(1)) * maxChange / 100.0) * 0.012
        f = torch.tensor(0.9, device=dev)
        Gb = (1 + (0.5 - getp(2)) * maxChange / 100.0) * 119.13
        SG = (1 + (0.5 - getp(3)) * maxChange / 100.0) * 0.025
        Vg = torch.tensor(1.45, device=dev)
        p2 = (1 + (0.5 - getp(4)) * maxChange / 100.0) * 0.012
        SI = (1 + (0.5 - getp(5)) * maxChange / 100.0) * 0.001035 / Vg
        Ipb = (1 + (0.5 - getp(6)) * maxChange / 100.0)
        alpha = torch.tensor(7.0, device=dev)
        kd = (1 + (0.5 - getp(7)) * maxChange / 100.0) * 0.026
        beta = torch.floor((1 + (0.5 - getp(9)) *maxChange / 100.0) * 15)
        Vi = torch.tensor(0.126, device=dev)
        ka2 = (1 + (0.5 - getp(8)) * maxChange / 100.0) * 0.014
        ke = torch.tensor(0.127, device=dev)
        bolusD = torch.floor((1 + (0.5 - getp(10)) * maxChange / 100.0) * 15)
        r2 = torch.tensor(0.8124, device=dev)

        # NEW: integer delays (nearest integer to beta/5 and bolusD/5), per (t,b)
        nBeta   = torch.round(beta   / 5.0).to(dtype=torch.long)     # [T,B]
        nBolusD = torch.round(bolusD / 5.0).to(dtype=torch.long)     # [T,B]

        # Get actual glucose data
        GVal = self.y_true2[:, :, 0]  # [T,B] - actual glucose values
    
        # Initialize state variables
        pmVal = torch.zeros_like(GVal, device=dev)
        Isc1Val = self.y_basal[:,:,0] / (kd * Vi)
        Isc2Val = kd * torch.div(Isc1Val, ka2 + 1e-12)
        IpVal = torch.mul(ka2, Isc2Val) / ke
        
        Qsto1Val = torch.zeros_like(GVal, device=dev)
        Ipb = torch.zeros_like(GVal, device=dev)
        
        Qsto2Val = torch.zeros_like(GVal, device=dev)
        QgutVal = torch.zeros_like(GVal, device=dev)
        RatVal = torch.zeros_like(GVal, device=dev)
        insVal = torch.zeros_like(GVal, device=dev)
        xVal = torch.zeros_like(GVal, device=dev)
        gVal = self.y_true2[:, :, 0].clone()
        y_ins = torch.zeros_like(GVal, device=dev)
        meal = torch.zeros_like(GVal, device=dev)

        # Expand dimensions for time series
        GVal = GVal.unsqueeze(2)  # [T,B,1]
        Isc1Val = Isc1Val.unsqueeze(2)
        Isc2Val = Isc2Val.unsqueeze(2)
        IpVal = IpVal.unsqueeze(2)
        xVal = xVal.unsqueeze(2)
        Qsto1Val = Qsto1Val.unsqueeze(2)
        Qsto2Val = Qsto2Val.unsqueeze(2)
        QgutVal = QgutVal.unsqueeze(2)
        RatVal = RatVal.unsqueeze(2)
        gVal = gVal.unsqueeze(2)
        y_ins = y_ins.unsqueeze(2)
        meal = meal.unsqueeze(2)

        # Simulation parameters - use actual data length
        limitLoop = min(144, self.y_true2.shape[2])
        tau = torch.tensor(5.0, device=dev)
        stableEps = torch.tensor(100000.0, device=dev)
        eps = torch.tensor(25.0, device=dev)

        # Medical simulation loop (adaptive length)
        Ipb = torch.mul((1 + (0.5 - getp(6)) * maxChange / 100.0) , IpVal[:,:,0])
        #pdb.set_trace()
        for i in range(1, limitLoop, 1):
            ka1 = torch.tensor(0.0, device=dev)
            Ipb = IpVal[:,:,0]
            shape1 = GVal[:,:,i-1].shape

            # Risk assessment for glucose levels
            D = torch.where(
                torch.logical_and(GVal[:,:,i-1] >= 60.0, GVal[:,:,i-1] < Gb),
                torch.ones_like(GVal[:,:,i-1]),
                torch.zeros_like(GVal[:,:,i-1])
            )
            E = torch.where(
                GVal[:,:,i-1] < 60.0,
                torch.ones_like(GVal[:,:,i-1]),
                torch.zeros_like(GVal[:,:,i-1])
            )
            safe_GVal = torch.maximum(GVal, eps)
            risk = 1+1.44*torch.mul(
                10 * torch.square(
                    torch.pow(torch.log(safe_GVal[:,:,i-1] + 1e-12), r2) - 
                    torch.pow(torch.log(torch.tensor(Gb, device=dev)), r2)
                ), D
            ) + 10 * torch.pow(
                torch.pow(torch.log(torch.tensor(60.0, device=dev)), r2) - 
                torch.pow(torch.log(torch.tensor(Gb, device=dev)), r2), 2
            ) * E
        
            risk = torch.abs(risk)

            # NEW: per-step delayed indices with "no input until delay" masking
            step = i - 1
            L_meal = self.y_meal.shape[2]
            L_ins  = self.y_ins.shape[2]

            # masks: 1 where delay has elapsed, 0 otherwise
            mask_meal = (step >= nBeta).to(dtype=self.y_meal.dtype, device=dev)   # [T,B]
            mask_ins  = (step >= nBolusD).to(dtype=self.y_ins.dtype,  device=dev) # [T,B]

            # safe indices for gather (we'll zero out using masks when delay not met)
            idx_meal = torch.clamp(step - nBeta,   min=0, max=L_meal-1)  # [T,B]
            idx_ins  = torch.clamp(step - nBolusD, min=0, max=L_ins-1)   # [T,B]

            # gather and apply masks (pre-delay -> 0)
            delayed_meal_full = self.y_meal.gather(2, idx_meal.unsqueeze(2)).squeeze(2)  # [T,B]
            delayed_ins_full  = self.y_ins.gather(2,  idx_ins.unsqueeze(2)).squeeze(2)   # [T,B]

            delayed_meal = delayed_meal_full * mask_meal
            delayed_ins  = delayed_ins_full  * mask_ins

            # Insulin dynamics (use delayed insulin)
            dummyIsc1 = Isc1Val[:,:,i-1] + tau * (
                -torch.mul(kd, Isc1Val[:,:,i-1]) + 
                (self.y_basal[:,:,i-1] + delayed_ins) / Vi
            )
            dummyIsc2 = Isc2Val[:,:,i-1] + tau * (
                torch.mul(kd, dummyIsc1) - torch.mul(ka2, Isc2Val[:,:,i-1])
            )
            dummyIp = IpVal[:,:,i-1] + tau * (
                torch.mul(ka2, dummyIsc2) - ke * IpVal[:,:,i-1]
            )

            # Meal absorption dynamics (use delayed meal)
            dummyQsto1 = Qsto1Val[:,:,i-1] + tau * (
                -torch.mul(kempt, Qsto1Val[:,:,i-1]) + delayed_meal
            )
            dummyQsto2 = Qsto2Val[:,:,i-1] + tau * (
                torch.mul(kempt, dummyQsto1) - torch.mul(kempt, Qsto2Val[:,:,i-1])
            )
            dummyQgut = QgutVal[:,:,i-1] + tau * (
                torch.mul(kempt, dummyQsto2) - torch.mul(kabs, QgutVal[:,:,i-1])
            )
            RatVal = f * torch.mul(kabs, dummyQgut)

            # Glucose dynamics
            dummyXVal = xVal[:,:,i-1] + tau * (
                -torch.mul(p2, xVal[:,:,i-1]) + torch.mul(p2,torch.mul(SI, (dummyIp - Ipb)))
            )
        
            # Glucose rate of change with safety constraints
            raw_mix = (-(SG + risk * dummyXVal) * gVal[:,:,i-1] + 
                      SG * Gb + (RatVal / Vg))
            raw_dG = gVal[:,:,i-1] + tau * raw_mix
        
            max_inc = torch.tensor(400.0, device=dev)
            mask = torch.logical_and(
                torch.isfinite(raw_dG),
                torch.abs(raw_dG - gVal[:,:,i-1]) <= max_inc
            )
            dummygVal = torch.where(mask, raw_dG, gVal[:,:,i-1])
        
            # Final glucose calculation with safety constraints
            dummyG1 = GVal[:,:,i-1] + tau * (-(1/alpha) * (GVal[:,:,i-1] - dummygVal))
            diffDummy = dummyG1 - GVal[:,:,i-1]
            mask = torch.abs(diffDummy) <= 3000.0
            dummyG1 = torch.where(mask, dummyG1, GVal[:,:,i-1])

            # Update state variables
            Isc1Val = torch.cat([Isc1Val, dummyIsc1.unsqueeze(2)], dim=2)
            Isc2Val = torch.cat([Isc2Val, dummyIsc2.unsqueeze(2)], dim=2)
            IpVal = torch.cat([IpVal, dummyIp.unsqueeze(2)], dim=2)
            Qsto1Val = torch.cat([Qsto1Val, dummyQsto1.unsqueeze(2)], dim=2)
            Qsto2Val = torch.cat([Qsto2Val, dummyQsto2.unsqueeze(2)], dim=2)
            QgutVal = torch.cat([QgutVal, dummyQgut.unsqueeze(2)], dim=2)
            gVal = torch.cat([gVal, dummygVal.unsqueeze(2)], dim=2)
            xVal = torch.cat([xVal, dummyXVal.unsqueeze(2)], dim=2)
            GVal = torch.cat([GVal, dummyG1.unsqueeze(2)], dim=2)
        

        # Calculate error: Root Mean Square Error (RMSE)
        err = torch.sqrt(torch.sum(
            torch.square(self.y_true2[:,:,0:limitLoop] - GVal) / limitLoop, dim=2
        ))
        #if torch.mean(err) < 2:
            #pdb.set_trace()
        return torch.mean(err)  # Return scalar for training


    def lossFV2(self):
        """
        Simplified loss function using RMSE.
        """
        dev = self.y_pred2.device
        T, B, _ = self.y_pred2.shape

        # Extract predicted parameters (11 parameters with Ã‚Â±95% variation)
        maxChange = 200.0
        getp = lambda k: self.y_pred2[:,:,k]  # [T,B]
        pt_in = f"Raw-Patient-{numID}.pt"
        state = torch.load(pt_in, map_location=device)
        P = state["params"]
        # Convert normalized predictions to physical parameters
        #kempt = (1 + (0.5 - getp(0)) * maxChange / 100.0) * 0.18
        #kabs = (1 + (0.5 - getp(1)) * maxChange / 100.0) * 0.012
        #f = torch.tensor(0.9, device=dev)
        #Gb = (1 + (0.5 - getp(2)) * maxChange / 100.0) * 119.13
        #SG = (1 + (0.5 - getp(3)) * maxChange / 100.0) * 0.025
        #Vg = torch.tensor(1.45, device=dev)
        #p2 = (1 + (0.5 - getp(4)) * maxChange / 100.0) * 0.012
        #SI = (1 + (0.5 - getp(5)) * maxChange / 100.0) * 0.001035 / Vg
        
        #alpha = torch.tensor(7.0, device=dev)
        #kd = (1 + (0.5 - getp(7)) * maxChange / 100.0) * 0.026
        #beta = torch.floor((1 + (0.5 - getp(9)) *maxChange / 100.0) * 15)
        
        #Vi = torch.tensor(0.126, device=dev)
        #ka2 = (1 + (0.5 - getp(8)) * maxChange / 100.0) * 0.014
        #ke = torch.tensor(0.127, device=dev)
        #bolusD = torch.floor((1 + (0.5 - getp(10)) * maxChange / 100.0) * 15)
        
        #r2 = torch.tensor(0.8124, device=dev)
        
        kempt  = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["kempt"])
        kabs   = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["kabs"])
        f      = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["f"])
        Gb     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["Gb"])
        SG     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["SG"])
        Vg     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["Vg"])
        p2     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["p2"])
        SI     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["SI"])
        Ipb    = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["Ipb"])
        alpha  = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["alpha"])
        kd     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["kd"])
        beta   = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["beta"])
        Vi     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["Vi"])
        ka2    = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["ka2"])
        ke     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["ke"])
        bolusD = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["bolusD"])
        r2     = (1 + (0.5 - getp(8)) * maxChange * 0 / 100.0) * float(P["r2"])
        
        
        
        
        pdb.set_trace()
        
        
        # NEW: integer delays (nearest integer to beta/5 and bolusD/5), per (t,b)
        nBeta   = torch.round(beta   / 5.0).to(dtype=torch.long)     # [T,B]
        nBolusD = torch.round(bolusD / 5.0).to(dtype=torch.long)     # [T,B]

        # Get actual glucose data
        GVal = self.y_true2[:, :, 0]  # [T,B] - actual glucose values
        #self.y_basal = self.y_basal
        #self.y_ins = self.y_ins
        # Initialize state variables
        pmVal = torch.zeros_like(GVal, device=dev)
        Isc1Val = (self.y_basal[:,:,0]) / (kd * Vi)
        Isc2Val = kd * torch.div(Isc1Val, ka2 + 1e-12)
        IpVal = torch.mul(ka2, Isc2Val) / ke
        
        Qsto1Val = torch.zeros_like(GVal, device=dev)
        Ipb = torch.zeros_like(GVal, device=dev)+Ipb
        Qsto2Val = torch.zeros_like(GVal, device=dev)
        QgutVal = torch.zeros_like(GVal, device=dev)
        RatVal = torch.zeros_like(GVal, device=dev)
        insVal = torch.zeros_like(GVal, device=dev)
        xVal = torch.zeros_like(GVal, device=dev)
        gVal = self.y_true2[:, :, 0].clone()
        y_ins = torch.zeros_like(GVal, device=dev)
        meal = torch.zeros_like(GVal, device=dev)

        # Expand dimensions for time series
        GVal = GVal.unsqueeze(2)  # [T,B,1]
        Isc1Val = Isc1Val.unsqueeze(2)
        Isc2Val = Isc2Val.unsqueeze(2)
        IpVal = IpVal.unsqueeze(2)
        xVal = xVal.unsqueeze(2)
        Qsto1Val = Qsto1Val.unsqueeze(2)
        Qsto2Val = Qsto2Val.unsqueeze(2)
        QgutVal = QgutVal.unsqueeze(2)
        RatVal = RatVal.unsqueeze(2)
        gVal = gVal.unsqueeze(2)
        y_ins = y_ins.unsqueeze(2)
        meal = meal.unsqueeze(2)

        # Simulation parameters - use actual data length
        limitLoop = min(144, self.y_true2.shape[2])
        tau = torch.tensor(5.0, device=dev)
        stableEps = torch.tensor(100000.0, device=dev)
        eps = torch.tensor(25.0, device=dev)
        #pdb.set_trace()
        # Medical simulation loop (adaptive length)
        #Ipb = torch.mul((1 + (0.5 - getp(6)) * maxChange / 100.0), 0.87)
        for i in range(1, limitLoop, 1):
            ka1 = torch.tensor(0.0, device=dev)
            Ipb = IpVal[:,:,0]
            shape1 = GVal[:,:,i-1].shape

            # Risk assessment for glucose levels
            D = torch.where(
                torch.logical_and(GVal[:,:,i-1] >= 60.0, GVal[:,:,i-1] < Gb),
                torch.ones_like(GVal[:,:,i-1]),
                torch.zeros_like(GVal[:,:,i-1])
            )
            E = torch.where(
                GVal[:,:,i-1] < 60.0,
                torch.ones_like(GVal[:,:,i-1]),
                torch.zeros_like(GVal[:,:,i-1])
            )
            safe_GVal = torch.maximum(GVal, eps)
            risk = 1+1.44*torch.mul(
                10 * torch.square(
                    torch.pow(torch.log(safe_GVal[:,:,i-1] + 1e-12), r2) - 
                    torch.pow(torch.log(torch.tensor(Gb, device=dev)), r2)
                ), D
            ) + 10 * torch.pow(
                torch.pow(torch.log(torch.tensor(60.0, device=dev)), r2) - 
                torch.pow(torch.log(torch.tensor(Gb, device=dev)), r2), 2
            ) * E
        
            risk = torch.abs(risk)

            # NEW: per-step delayed indices with "no input until delay" masking
            step = i - 1
            L_meal = self.y_meal.shape[2]
            L_ins  = self.y_ins.shape[2]

            # masks: 1 where delay has elapsed, 0 otherwise
            mask_meal = (step >= nBeta).to(dtype=self.y_meal.dtype, device=dev)   # [T,B]
            mask_ins  = (step >= nBolusD).to(dtype=self.y_ins.dtype,  device=dev) # [T,B]

            # safe indices for gather (we'll zero out using masks when delay not met)
            idx_meal = torch.clamp(step - nBeta,   min=0, max=L_meal-1)  # [T,B]
            idx_ins  = torch.clamp(step - nBolusD, min=0, max=L_ins-1)   # [T,B]

            # gather and apply masks (pre-delay -> 0)
            delayed_meal_full = self.y_meal.gather(2, idx_meal.unsqueeze(2)).squeeze(2)  # [T,B]
            delayed_ins_full  = self.y_ins.gather(2,  idx_ins.unsqueeze(2)).squeeze(2)   # [T,B]

            delayed_meal = delayed_meal_full * mask_meal
            delayed_ins  = delayed_ins_full  * mask_ins

            # Insulin dynamics (use delayed insulin)
            dummyIsc1 = Isc1Val[:,:,i-1] + tau * (
                -torch.mul(kd, Isc1Val[:,:,i-1]) + 
                (self.y_basal[:,:,i-1] + delayed_ins) / Vi
            )
            dummyIsc2 = Isc2Val[:,:,i-1] + tau * (
                torch.mul(kd, dummyIsc1) - torch.mul(ka2, Isc2Val[:,:,i-1])
            )
            dummyIp = IpVal[:,:,i-1] + tau * (
                torch.mul(ka2, dummyIsc2) - ke * IpVal[:,:,i-1]
            )

            # Meal absorption dynamics (use delayed meal)
            dummyQsto1 = Qsto1Val[:,:,i-1] + tau * (
                -torch.mul(kempt, Qsto1Val[:,:,i-1]) + delayed_meal
            )
            dummyQsto2 = Qsto2Val[:,:,i-1] + tau * (
                torch.mul(kempt, dummyQsto1) - torch.mul(kempt, Qsto2Val[:,:,i-1])
            )
            dummyQgut = QgutVal[:,:,i-1] + tau * (
                torch.mul(kempt, dummyQsto2) - torch.mul(kabs, QgutVal[:,:,i-1])
            )
            RatVal = f * torch.mul(kabs, dummyQgut)

            # Glucose dynamics
            dummyXVal = xVal[:,:,i-1] + tau * (
                -torch.mul(p2, xVal[:,:,i-1]) + torch.mul(p2,torch.mul(SI, (dummyIp - Ipb)))
            )
        
            # Glucose rate of change with safety constraints
            raw_mix = (-(SG + risk * dummyXVal) * gVal[:,:,i-1] + 
                      SG * Gb + (RatVal / Vg))
            raw_dG = gVal[:,:,i-1] + tau * raw_mix
        
            max_inc = torch.tensor(400.0, device=dev)
            mask = torch.logical_and(
                torch.isfinite(raw_dG),
                torch.abs(raw_dG - gVal[:,:,i-1]) <= max_inc
            )
            dummygVal = torch.where(mask, raw_dG, gVal[:,:,i-1])
        
            # Final glucose calculation with safety constraints
            dummyG1 = GVal[:,:,i-1] + tau * (-(1/alpha) * (GVal[:,:,i-1] - dummygVal))
            diffDummy = dummyG1 - GVal[:,:,i-1]
            mask = torch.abs(diffDummy) <= 3000.0
            dummyG1 = torch.where(mask, dummyG1, GVal[:,:,i-1])

            # Update state variables
            Isc1Val = torch.cat([Isc1Val, dummyIsc1.unsqueeze(2)], dim=2)
            Isc2Val = torch.cat([Isc2Val, dummyIsc2.unsqueeze(2)], dim=2)
            IpVal = torch.cat([IpVal, dummyIp.unsqueeze(2)], dim=2)
            Qsto1Val = torch.cat([Qsto1Val, dummyQsto1.unsqueeze(2)], dim=2)
            Qsto2Val = torch.cat([Qsto2Val, dummyQsto2.unsqueeze(2)], dim=2)
            QgutVal = torch.cat([QgutVal, dummyQgut.unsqueeze(2)], dim=2)
            gVal = torch.cat([gVal, dummygVal.unsqueeze(2)], dim=2)
            xVal = torch.cat([xVal, dummyXVal.unsqueeze(2)], dim=2)
            GVal = torch.cat([GVal, dummyG1.unsqueeze(2)], dim=2)
        

        # Calculate error: Root Mean Square Error (RMSE)
        err = torch.sqrt(torch.sum(
            torch.square(self.y_true2[:,:,0:limitLoop] - GVal) / limitLoop, dim=2
        ))
        #pdb.set_trace()        
        #if torch.mean(err) < 2:
            #pdb.set_trace()
        return GVal  # Return scalar for training    
            
        

    def forward(self):
        """Main loss function - uses lossF for training"""
        if self.option == 1:
            return self.lossF()
        else:
            return self.lossFV2()
# ----------------------------
# Data Handler
# ----------------------------
class HarData:
    def __init__(self, seq_len=16):
        print(f"Parsing for Patient File {numID}")
        
        # Load pregnancy data from pregnancySim-main directory
        preg_prefix = f"data/har/UCI HAR Dataset/trainSim/P{numID}_"
        train_x = np.loadtxt(preg_prefix + "glucose.txt")
        train_y = (np.loadtxt(preg_prefix + "glucose.txt") - 1)
        train_ins = np.loadtxt(preg_prefix + "bolus.txt")  # No scaling for pregnancy data
        train_meal = np.loadtxt(preg_prefix + "meal.txt")
        train_basal = np.loadtxt(preg_prefix + "basal.txt")  # No scaling for pregnancy data
        train_initIsc1 = np.loadtxt(preg_prefix + "Isc1.txt")
        train_initIsc2 = np.loadtxt(preg_prefix + "Isc2.txt")
        train_initIp = np.loadtxt(preg_prefix + "Ip.txt")
        train_BW = np.loadtxt(preg_prefix + "BW.txt")
        train_u2ss = np.loadtxt(preg_prefix + "u2ss.txt")
        
        print(f"train_x: {train_x.shape}")
        print(f"train_y: {train_y.shape}")
        print(f"train_ins: {train_ins.shape}")
        print(f"train_meal: {train_meal.shape}")
        print(f"train_basal: {train_basal.shape}")
        print(f"train_initIsc1: {train_initIsc1.shape}")
        print(f"train_initIsc2: {train_initIsc2.shape}")
        print(f"train_initIp: {train_initIp.shape}")
        print(f"train_BW: {train_BW.shape}")
        print(f"train_u2ss: {train_u2ss.shape}")

        # Load test data from pregnancy test directory
        test_prefix = f"data/har/UCI HAR Dataset/trainSim/P{numID}_"
        test_x = np.loadtxt(test_prefix + "glucose.txt")
        test_y = (np.loadtxt(test_prefix + "glucose.txt") - 1)
        test_ins = np.loadtxt(test_prefix + "bolus.txt")  # No scaling for pregnancy data
        test_meal = np.loadtxt(test_prefix + "meal.txt")
        test_basal = np.loadtxt(test_prefix + "basal.txt")  # No scaling for pregnancy data
        test_initIsc1 = np.loadtxt(test_prefix + "Isc1.txt")
        test_initIsc2 = np.loadtxt(test_prefix + "Isc2.txt")
        test_initIp = np.loadtxt(test_prefix + "Ip.txt")
        test_BW = np.loadtxt(test_prefix + "BW.txt")
        test_u2ss = np.loadtxt(test_prefix + "u2ss.txt")
        
        print(f"test_x: {test_x.shape}")
        print(f"test_y: {test_y.shape}")
        print(f"test_ins: {test_ins.shape}")
        print(f"test_meal: {test_meal.shape}")
        print(f"test_basal: {test_basal.shape}")
        print(f"test_initIsc1: {test_initIsc1.shape}")
        print(f"test_initIsc2: {test_initIsc2.shape}")
        print(f"test_initIp: {test_initIp.shape}")
        print(f"test_BW: {test_BW.shape}")
        print(f"test_u2ss: {test_u2ss.shape}")

        # Get Nloop from data
        global Nloop
        Nloop = test_x.shape[1]
        print(f"Nloop {Nloop}")

        # Create sequences
        train_x, train_y = cut_in_sequences(train_x, train_y, seq_len)
        train_ins, train_meal = cut_in_sequences(train_ins, train_meal, seq_len)
        train_basal, train_initIsc1 = cut_in_sequences(train_basal, train_initIsc1, seq_len)
        train_initIsc2, train_initIp = cut_in_sequences(train_initIsc2, train_initIp, seq_len)
        train_BW, train_u2ss = cut_in_sequences(train_BW, train_u2ss, seq_len)

        test_x, test_y = cut_in_sequences(test_x, test_y, seq_len, inc=8)
        test_ins, test_meal = cut_in_sequences(test_ins, test_meal, seq_len, inc=8)
        test_basal, test_initIsc1 = cut_in_sequences(test_basal, test_initIsc1, seq_len, inc=8)
        test_initIsc2, test_initIp = cut_in_sequences(test_initIsc2, test_initIp, seq_len, inc=8)
        test_BW, test_u2ss = cut_in_sequences(test_BW, test_u2ss, seq_len, inc=8)
        
        print(f"Total number of testing sequences: {test_initIsc1.shape[1]}")

        # Validation split
        valid_size = int(0.1 * train_x.shape[1])
        print(f"Validation split: {valid_size}, training split: {train_x.shape[1] - valid_size}")

        # Split data
        self.valid_x = train_x[:, :valid_size]
        self.valid_ins = train_ins[:, :valid_size]
        self.valid_meal = train_meal[:, :valid_size]
        self.valid_y = train_y[:, :valid_size]
        self.valid_basal = train_basal[:, :valid_size]
        self.valid_initIsc1 = train_initIsc1[:, :valid_size]
        self.valid_initIsc2 = train_initIsc2[:, :valid_size]
        self.valid_initIp = train_initIp[:, :valid_size]
        self.valid_BW = train_BW[:, :valid_size]
        self.valid_u2ss = train_u2ss[:, :valid_size]

        self.train_x = train_x[:, valid_size:]
        self.train_ins = train_ins[:, valid_size:]
        self.train_meal = train_meal[:, valid_size:]
        self.train_y = train_y[:, valid_size:]
        self.train_basal = train_basal[:, valid_size:]
        self.train_initIsc1 = train_initIsc1[:, valid_size:]
        self.train_initIsc2 = train_initIsc2[:, valid_size:]
        self.train_initIp = train_initIp[:, valid_size:]
        self.train_BW = train_BW[:, valid_size:]
        self.train_u2ss = train_u2ss[:, valid_size:]

        self.test_x = test_x
        self.test_ins = test_ins
        self.test_meal = test_meal
        self.test_y = test_y
        self.test_basal = test_basal
        self.test_initIsc1 = test_initIsc1
        self.test_initIsc2 = test_initIsc2
        self.test_initIp = test_initIp
        self.test_BW = test_BW
        self.test_u2ss = test_u2ss

        print(f"Total number of test sequences: {self.test_x.shape[1]}")

    def iterate_train(self, batch_size=32):
        """Generate training batches"""
        total_seqs = self.train_x.shape[1]
        permutation = np.random.permutation(total_seqs)
        total_batches = total_seqs // batch_size

        for i in range(total_batches):
            start = i * batch_size
            end = start + batch_size
            batch_x = self.train_x[:, start:end]
            batch_ins = self.train_ins[:, start:end]
            batch_mL = self.train_meal[:, start:end]
            batch_y = self.train_x[:, start:end]  # Using x as target for glucose prediction
            batch_basal = self.train_basal[:, start:end]
            batch_initIsc1 = self.train_initIsc1[:, start:end]
            batch_initIsc2 = self.train_initIsc2[:, start:end]
            
            batch_initIp = self.train_initIp[:, start:end]
            batch_BW = self.train_BW[:, start:end]
            batch_u2ss = self.train_u2ss[:, start:end]

            yield (batch_x, batch_y, batch_ins, batch_mL, batch_basal, 
                   batch_initIsc1, batch_initIsc2, batch_initIp, batch_BW, batch_u2ss)

# ----------------------------
# LTC (Liquid Time Constant) Network Implementation
# ----------------------------
# Using official LTC implementation from ncps library
# No custom implementation needed - using the official, peer-reviewed LTC

class NODE(nn.Module):
    def __init__(self, input_size, hidden_size, cell_clip=-1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=False)
    
    def forward(self, x, h0=None):
        return self.rnn(x, h0)

class CTGRU(nn.Module):
    def __init__(self, input_size, hidden_size, cell_clip=-1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=False)
    
    def forward(self, x, h0=None):
        return self.gru(x, h0)

class CTRNN(nn.Module):
    def __init__(self, input_size, hidden_size, cell_clip=-1, global_feedback=True):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=False)
    
    def forward(self, x, h0=None):
        return self.rnn(x, h0)

# ----------------------------
# Main Model
# ----------------------------
class HarModel(nn.Module):
    def __init__(self, model_type, model_size, learning_rate=0.001):
        super().__init__()
        self.model_type = model_type
        self.model_size = model_size
        self.constrain_op = None

        # We feed the full glucose data as input feature => input_size = Nloop
        input_size = Nloop

        print("Beginning")

        if model_type == "lstm":
            self.rnn = nn.LSTM(input_size, model_size, batch_first=False)
        elif model_type.startswith("ltc"):
            # Using official LTC implementation from ncps library
            learning_rate = 0.01  # LTC needs higher learning rate
            
            # Create official LTC with proper configuration
            self.wm = LTC(
                input_size=input_size,
                units=model_size,
                return_sequences=True,
                batch_first=False,  # Time-major format
                mixed_memory=False,  # No memory cell for simplicity
                ode_unfolds=6,  # Number of ODE solver steps
                epsilon=1e-8  # Numerical stability
            )
            self.rnn = self.wm
            # Official LTC handles parameter constraints internally
            self.constrain_op = None
        elif model_type == "node":
            self.rnn = NODE(input_size, model_size)
        elif model_type == "ctgru":
            self.rnn = CTGRU(input_size, model_size)
        elif model_type == "ctrnn":
            self.rnn = CTRNN(input_size, model_size)
        else:
            raise ValueError(f"Unknown model type '{model_type}'")

        self.dense = nn.Linear(model_size, 11)  # 11 medical parameters
        self.sigmoid = nn.Sigmoid()

        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.to(device)

        # Results / checkpoints (mirrors TF paths)
        self.result_file = os.path.join("results", "har", f"{model_type}_{model_size}.csv")
        os.makedirs(os.path.dirname(self.result_file), exist_ok=True)
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch, train loss, train accuracy, valid loss, valid accuracy, test loss, test accuracy\n")

        self.checkpoint_path = os.path.join("torch_sessions", "har", f"{model_type}")
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

    def forward(self, x):
        """
        x: [T, B, Nloop] - glucose data
        Returns y: [T, B, 11] - 11 medical parameters
        """
        if self.model_type.startswith("ltc"):
            # Official LTC returns (output, hidden_state) tuple
            out, _ = self.rnn(x)           # [T,B,H]
        else:
            # Other RNNs return (output, hidden_state) tuple
            out, _ = self.rnn(x)           # [T,B,H]
        
        T, B, H = out.shape
        y = self.sigmoid(self.dense(out.reshape(T*B, H))).reshape(T, B, 11)
        return y

    def save(self):
        torch.save(self.state_dict(), self.checkpoint_path + ".pth")

    def restore(self):
        if os.path.isfile(self.checkpoint_path + ".pth"):
            self.load_state_dict(torch.load(self.checkpoint_path + ".pth", map_location=device))

    def compute_loss(self, y_pred, target_y, insulin, meal, basal, initIsc1, initIsc2, initIp, BW, u2ss, option):
        """
        Build the loss object and call .forward().
        """
        loss_fn = Custom_CE_Loss(target_y, y_pred, insulin, meal, basal, initIsc1, initIsc2, initIp, BW, u2ss, option)
        return loss_fn.forward()

    def _simulate_glucose_from_params(self,target_y, y_pred, insulin, meal, basal, initIsc1, initIsc2, initIp, BW, u2ss):
        """
        Simulate glucose values from predicted parameters for RMSE calculation.
        Returns predicted glucose values with same shape as input data.
        """
        dev = y_pred.device
        T, B, _ = y_pred.shape
        
        # Extract predicted parameters (11 parameters with Ã‚Â±95% variation)
        maxChange = 200.0
        getp = lambda k: y_pred[:,:,k]  # [T,B]
        
        # Convert normalized predictions to physical parameters
        kempt = (1 + (0.5 - getp(0)) * maxChange / 100.0) * 0.18
        kabs = (1 + (0.5 - getp(1)) * maxChange / 100.0) * 0.012
        f = torch.tensor(0.9, device=dev)
        Gb = (1 + (0.5 - getp(2)) * maxChange / 100.0) * 119.13
        SG = (1 + (0.5 - getp(3)) * maxChange / 100.0) * 0.025
        Vg = torch.tensor(1.45, device=dev)
        p2 = (1 + (0.5 - getp(4)) * maxChange / 100.0) * 0.012
        SI = (1 + (0.5 - getp(5)) * maxChange / 100.0) * 0.001035 / Vg
        Ipb = (1 + (0.5 - getp(6)) * maxChange / 100.0)
        alpha = torch.tensor(7.0, device=dev)
        kd = (1 + (0.5 - getp(7)) * maxChange / 100.0) * 0.026
        beta = torch.floor((1 + (0.5 - getp(9)) * maxChange / 100.0) * 15)
        Vi = torch.tensor(0.126, device=dev)
        ka2 = (1 + (0.5 - getp(8)) * maxChange / 100.0) * 0.014
        ke = torch.tensor(0.127, device=dev)
        bolusD = torch.floor((1 + (0.5 - getp(10)) * maxChange / 100.0) * 5)
        r2 = torch.tensor(0.8124, device=dev)

        # Initialize state variables
        GVal = torch.zeros(T, B, device=dev)
        Isc1Val = torch.zeros(T, B, device=dev)
        Isc2Val = torch.zeros(T, B, device=dev)
        IpVal = torch.zeros(T, B, device=dev)
        
        Qsto1Val = torch.zeros(T, B, device=dev)
        Qsto2Val = torch.zeros(T, B, device=dev)
        QgutVal = torch.zeros(T, B, device=dev)
        RatVal = torch.zeros(T, B, device=dev)
        xVal = torch.zeros(T, B, device=dev)
        gVal = torch.zeros(T, B, device=dev)
        
        # Set initial values
        kd_mean = torch.mean(kd, dim=0)  # [B]
        ka2_mean = torch.mean(ka2, dim=0)  # [B]
        Isc1Val[0] = basal[0,:,0] / (kd_mean * Vi)  # Use first time step
        Isc2Val[0] = kd_mean * torch.div(Isc1Val[0], ka2_mean + 1e-12)
        IpVal[0] = torch.mul(ka2_mean, Isc2Val[0]) / ke

        # Simulation parameters
        limitLoop = min(144, T)
        tau = torch.tensor(5.0, device=dev)
        eps = torch.tensor(25.0, device=dev)

        # Medical simulation loop
        for i in range(limitLoop):
            if i == 0:
                # Initial glucose value
                GVal[i] = torch.ones(B, device=dev) * target_y[0,0,0]  # Start with basal glucose
                continue
                
            Ipb = IpVal[i-1]
            
            # Risk assessment for glucose levels
            D = torch.where(
                torch.logical_and(GVal[i-1] >= 60.0, GVal[i-1] < Gb),
                torch.ones_like(GVal[i-1]),
                torch.zeros_like(GVal[i-1])
            )
            E = torch.where(
                GVal[i-1] < 60.0,
                torch.ones_like(GVal[i-1]),
                torch.zeros_like(GVal[i-1])
            )
            safe_GVal = torch.maximum(GVal[i-1], eps)
            risk = 1 + 1.44*torch.mul(
                10 * torch.square(
                    torch.pow(torch.log(safe_GVal + 1e-12), r2) - 
                    torch.pow(torch.log(torch.tensor(119.13, device=dev)), r2)
                ), D
            ) + 10 * torch.pow(
                torch.pow(torch.log(torch.tensor(60.0, device=dev)), r2) - 
                torch.pow(torch.log(torch.tensor(119.13, device=dev)), r2), 2
            ) * E
            
            risk = torch.abs(risk)

            # Insulin dynamics - use mean parameters across time for simplicity
            kd_mean = torch.mean(kd, dim=0)  # [B]
            ka2_mean = torch.mean(ka2, dim=0)  # [B]
            dummyIsc1 = Isc1Val[i-1] + tau * (
                -torch.mul(kd_mean, Isc1Val[i-1]) + 
                (basal[0,:,i-1] + insulin[0,:,i-1]) / Vi  # Use first time step
            )
            dummyIsc2 = Isc2Val[i-1] + tau * (
                torch.mul(kd_mean, dummyIsc1) - torch.mul(ka2_mean, Isc2Val[i-1])
            )
            dummyIp = IpVal[i-1] + tau * (
                torch.mul(ka2_mean, dummyIsc2) - ke * IpVal[i-1]
            )

            # Meal absorption dynamics
            kempt_mean = torch.mean(kempt, dim=0)  # [B]
            kabs_mean = torch.mean(kabs, dim=0)  # [B]
            dummyQsto1 = Qsto1Val[i-1] + tau * (
                -torch.mul(kempt_mean, Qsto1Val[i-1]) + meal[0,:,i-1]  # Use first time step
            )
            dummyQsto2 = Qsto2Val[i-1] + tau * (
                torch.mul(kempt_mean, dummyQsto1) - torch.mul(kempt_mean, Qsto2Val[i-1])
            )
            dummyQgut = QgutVal[i-1] + tau * (
                torch.mul(kempt_mean, dummyQsto2) - torch.mul(kabs_mean, QgutVal[i-1])
            )
            RatVal[i] = f * torch.mul(kabs_mean, dummyQgut)

            # Glucose dynamics
            p2_mean = torch.mean(p2, dim=0)  # [B]
            SI_mean = torch.mean(SI, dim=0)  # [B]
            SG_mean = torch.mean(SG, dim=0)  # [B]
            Gb_mean = torch.mean(Gb, dim=0)  # [B]
            dummyXVal = xVal[i-1] + tau * (
                -torch.mul(p2_mean, xVal[i-1]) + 
                torch.mul(p2_mean,torch.mul(SI_mean, (dummyIp - Ipb)))
            )
            
            # Glucose rate of change with safety constraints
            raw_mix = (-(SG_mean + risk * dummyXVal) * gVal[i-1] + 
                      SG_mean * Gb_mean + (RatVal[i] / Vg))
            raw_dG = gVal[i-1] + tau * raw_mix
            
            max_inc = torch.tensor(400.0, device=dev)
            mask = torch.logical_and(
                torch.isfinite(raw_dG),
                torch.abs(raw_dG - gVal[i-1]) <= max_inc
            )
            dummygVal = torch.where(mask, raw_dG, gVal[i-1])
            
            # Final glucose calculation with safety constraints
            dummyG1 = GVal[i-1] + tau * (-(1/alpha) * (GVal[i-1] - dummygVal))
            diffDummy = dummyG1 - GVal[i-1]
            mask = torch.abs(diffDummy) <= 3000.0
            dummyG1 = torch.where(mask, dummyG1, GVal[i-1])
            #pdb.set_trace()
            # Update state variables
            Isc1Val[i] = dummyIsc1
            Isc2Val[i] = dummyIsc2
            IpVal[i] = dummyIp
            Qsto1Val[i] = dummyQsto1
            Qsto2Val[i] = dummyQsto2
            QgutVal[i] = dummyQgut
            gVal[i] = dummygVal
            xVal[i] = dummyXVal
            GVal[i] = dummyG1

        return GVal

    def fit(self, gesture_data, epochs, verbose=True, log_period=50):
        best_valid_loss = float("inf")
        best_valid_stats = (0, 0, 0, 0, 0, 0, 0, 0)

        self.save()  # save initial

        for e in range(epochs):
            # Eval pass at log period
            if e % log_period == 0:
                print(f"x data shape: {gesture_data.test_x.shape}")
                print(f"y data shape: {gesture_data.valid_y.shape}")

                self.eval()
                with torch.no_grad():
                    # Convert numpy -> torch and move to device
                    def tens(a): return torch.tensor(a, dtype=torch.float32, device=device)
                    
                    t_x = tens(gesture_data.test_x)
                    v_x = tens(gesture_data.valid_x)
                    t_pred = self.forward(t_x)
                    v_pred = self.forward(v_x)

                    # Build label tensors
                    t_y = tens(gesture_data.test_x)  # Using x as target
                    v_y = tens(gesture_data.valid_x)

                    # Other inputs
                    test_loss = self.compute_loss(
                        t_pred, t_y,
                        tens(gesture_data.test_ins), tens(gesture_data.test_meal),
                        tens(gesture_data.test_basal), tens(gesture_data.test_initIsc1),
                        tens(gesture_data.test_initIsc2), tens(gesture_data.test_initIp),
                        tens(gesture_data.test_BW), tens(gesture_data.test_u2ss), 1
                    )
                    valid_loss = self.compute_loss(
                        v_pred, v_y,
                        tens(gesture_data.valid_ins), tens(gesture_data.valid_meal),
                        tens(gesture_data.valid_basal), tens(gesture_data.valid_initIsc1),
                        tens(gesture_data.valid_initIsc2), tens(gesture_data.valid_initIp),
                        tens(gesture_data.valid_BW), tens(gesture_data.valid_u2ss), 1
                    )

                test_acc = 0.0   # TF had a dummy accuracy; keep parity
                valid_acc = 0.0

                # Accuracy metric -> higher is better
                if valid_loss < best_valid_loss and e > 0:
                    best_valid_loss = valid_loss
                    best_valid_stats = (
                        e,
                        np.mean(losses) if 'losses' in locals() else 0.0,
                        np.mean(accs) * 100 if 'accs' in locals() else 0.0,
                        valid_loss.item(), valid_acc * 100,
                        test_loss.item(), test_loss.item(), test_acc * 100
                    )
                    self.save()

            # Training
            losses = []
            mardLoss = []
            accs = []
            tY = []

            for batch_x, batch_y, batch_ins, batch_mL, batch_basal, batch_initIsc1, batch_initIsc2, batch_initIp, batch_BW, batch_u2ss in gesture_data.iterate_train(batch_size=16):
                self.train()
                
                # Convert to tensors
                def tens(a): return torch.tensor(a, dtype=torch.float32, device=device)
                
                batch_x = tens(batch_x)
                batch_y = tens(batch_y)
                batch_ins = tens(batch_ins)
                batch_mL = tens(batch_mL)
                batch_basal = tens(batch_basal)
                batch_initIsc1 = tens(batch_initIsc1)
                batch_initIsc2 = tens(batch_initIsc2)
                batch_initIp = tens(batch_initIp)
                batch_BW = tens(batch_BW)
                batch_u2ss = tens(batch_u2ss)

                # Forward pass
                y_pred = self.forward(batch_x)
                loss = self.compute_loss(y_pred, batch_y, batch_ins, batch_mL, batch_basal, 
                                       batch_initIsc1, batch_initIsc2, batch_initIp, batch_BW, batch_u2ss, 1)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Official LTC handles parameter constraints internally
                # No need for custom constraint operations

                tY.append(torch.mean(torch.mean(y_pred, dim=0), dim=0))
                losses.append(loss.item())
                mardLoss.append(loss.item())  # Using same loss for both
                accs.append(0.0)  # Dummy accuracy

            losses2 = losses[:-1] if len(losses) > 1 else losses
            mardLosses2 = mardLoss[:-1] if len(mardLoss) > 1 else mardLoss
            print(f"loss: {sum(losses2)/len(losses2) if losses2 else 0.0}")

            newLoss = sum(losses2)/len(losses2) if losses2 else 0.0
            newMardLoss = sum(mardLosses2)/len(mardLosses2) if mardLosses2 else 0.0

            # Extract learned parameters (same as TensorFlow)
            if 'tY' in locals() and tY:
                tyMean2 = torch.stack(tY).mean(dim=0)  # Average across batches
                maxChange = 200.0
                kempt = float((1 + (0.5 - tyMean2[0]) * maxChange / 100.0) * 0.18)
                kabs = float((1 + (0.5 - tyMean2[1]) * maxChange / 100.0) * 0.012)
                f = 0.9
                Gb = float((1 + (0.5 - tyMean2[2]) * maxChange / 100.0) * 119.13)
                SG = float((1 + (0.5 - tyMean2[3]) * maxChange / 100.0) * 0.025)
                Vg = 1.45
                p2 = float((1 + (0.5 - tyMean2[4]) * maxChange / 100.0) * 0.012)
                SI = float((1 + (0.5 - tyMean2[5]) * maxChange / 100.0) * 0.001035 / Vg)
                Ipb = float((1 + (0.5 - tyMean2[6]) * maxChange / 100.0))
                alpha = 7
                kd = float((1 + (0.5 - tyMean2[7]) * maxChange / 100.0) * 0.026)
                beta = float((1 + (0.5 - tyMean2[9]) * maxChange / 100.0) * 15)
                Vi = 0.126
                ka2 = float((1 + (0.5 - tyMean2[8]) * maxChange / 100.0) * 0.014)
                ke = 0.127
                bolusD = float((1 + (0.5 - tyMean2[10]) * maxChange / 100.0) * 15)
                r2 = 0.8124

                print(f"kempt: {kempt}")
                print(f"kabs: {kabs}")
                print(f"Gb: {Gb}")
                print(f"SG: {SG}")
                print(f"p2: {p2}")
                

            if verbose and e % log_period == 0:
                print(f"Epochs {e:03d}, train loss: {np.mean(losses) if losses else 0.0:0.2f}, "
                      f"train accuracy: {np.mean(accs)*100 if accs else 0.0:0.2f}%, "
                      f"valid loss: {best_valid_loss if best_valid_loss < float('inf') else 0.0:0.2f}, "
                      f"valid accuracy: {0.0:0.2f}%, "
                      f"test loss: {0.0:0.2f}, test accuracy: {0.0:0.2f}%")

        # Restore "best" checkpoint (parity)
        self.restore()
        best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_lossV2, test_acc = best_valid_stats
        print(f"Best epoch {best_epoch:03d}, train loss: {train_loss:0.2f}, train accuracy: {train_acc:0.2f}%, "
              f"valid loss: {valid_loss:0.2f}, valid accuracy: {valid_acc:0.2f}%, "
              f"test loss: {test_loss:0.2f}, test MARD: {test_lossV2:0.2f}, test accuracy: {test_acc:0.2f}%")

        # Write results file (parity)
        with open(self.result_file, "a") as f:
            f.write(f"{best_epoch:03d}, {train_loss:0.2f}, {train_acc:0.2f}, "
                    f"{valid_loss:0.2f}, {valid_acc:0.2f}, {test_loss:0.2f}, {test_acc:0.2f}\n")

        # Extract REAL learned parameters from model predictions (EXACT TensorFlow logic)
        self.eval()
        with torch.no_grad():
            # Get predictions from the model
            t_x = torch.tensor(gesture_data.test_x, dtype=torch.float32, device=device)
            t_pred = self.forward(t_x)  # [T,B,11] - 11 predicted parameters
            
            # Extract mean predictions (EXACT same as TensorFlow)
            tyMean2 = t_pred.mean(dim=0).mean(dim=0)  # Average across time and batch -> [11]
            torch.save(tyMean2.detach().cpu(), f"mean_logits_P{numID}.pt")
            # Convert normalized predictions to physical parameters (EXACT same as TensorFlow)
            
            
            
            
            maxChange = 200.0
            kempt = float((1 + (0.5 - tyMean2[0]) * maxChange / 100.0) * 0.18)
            kabs = float((1 + (0.5 - tyMean2[1]) * maxChange / 100.0) * 0.012)
            f = 0.9
            Gb = float((1 + (0.5 - tyMean2[2]) * maxChange / 100.0) * 119.13)
            SG = float((1 + (0.5 - tyMean2[3]) * maxChange / 100.0) * 0.025)
            Vg = 1.45
            p2 = float((1 + (0.5 - tyMean2[4]) * maxChange / 100.0) * 0.012)
            SI = float((1 + (0.5 - tyMean2[5]) * maxChange / 100.0) * 0.001035 / Vg)
            
            
            alpha = 7
            kd = float((1 + (0.5 - tyMean2[7]) * maxChange / 100.0) * 0.026)
            beta = float((1 + (0.5 - tyMean2[9]) * maxChange / 100.0) * 15)
            Vi = 0.126
            ka2 = float((1 + (0.5 - tyMean2[8]) * maxChange / 100.0) * 0.014)
            ke = 0.127
            bolusD = float((1 + (0.5 - tyMean2[10]) * maxChange / 100.0) * 15)
            r2 = 0.8124
            
            Isc1Val0 = gesture_data.test_basal[0,0,0] / (kd * Vi)  # Use first time step
            Isc2Val0 = kd * torch.div(Isc1Val0, ka2 + 1e-12)
            IpVal0 = torch.mul(ka2, Isc2Val0) / ke
            Ipb = float((1 + (0.5 - tyMean2[6]) * maxChange / 100.0)) * IpVal0
            
            print(f"LEARNED MEDICAL PARAMETERS:")
            print(f"  kempt={kempt:.6f}, kabs={kabs:.6f}, f={f:.1f}")
            print(f"  Gb={Gb:.6f}, SG={SG:.6f}, Vg={Vg:.2f}")
            print(f"  p2={p2:.6f}, SI={SI:.8f}, Ipb={Ipb:.6f}")
            print(f"  alpha={alpha}, kd={kd:.6f}, beta={beta:.1f}")
            print(f"  Vi={Vi:.3f}, ka2={ka2:.6f}, ke={ke:.3f}")
            print(f"  bolusD={bolusD:.1f}, r2={r2:.4f}")
            
            # ----- SAVE PARAMS -----
            params = {
                "kempt": float(kempt),
                "kabs": float(kabs),
                "f": float(f),
                "Gb": float(Gb),
                "SG": float(SG),
                "Vg": float(Vg),
                "p2": float(p2),
                "SI": float(SI),
                "Ipb": float(Ipb),
                "alpha": float(alpha),
                "kd": float(kd),
                "beta": float(beta),
                "Vi": float(Vi),
                "ka2": float(ka2),
                "ke": float(ke),
                "bolusD": float(bolusD),
                "r2": float(r2),
    
            }
            
            state = {
                "params": params,  # reuse the dict from above
            }
            pt_path = f"Raw-Patient-{numID}.pt"
            torch.save(state, pt_path)
            print(f"[saved] parameters -> {pt_path}")

        # Calculate RMSE for model evaluation
        print("\n" + "="*60)
        print("CALCULATING RMSE FOR MODEL EVALUATION")
        print("="*60)
        
        # Get predictions from the trained model
        with torch.no_grad():
            test_x_tensor = torch.tensor(gesture_data.test_x, dtype=torch.float32, device=device)
            predictions = self.forward(test_x_tensor)  # [T, B, 11] - predicted parameters
            
            # Convert predictions to glucose values using the medical simulation
            predicted_glucose = self.compute_loss( 
                predictions,
                test_x_tensor,
                torch.tensor(gesture_data.test_ins, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_meal, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_basal, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_initIsc1, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_initIsc2, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_initIp, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_BW, dtype=torch.float32, device=device),
                torch.tensor(gesture_data.test_u2ss, dtype=torch.float32, device=device), 
                2
            )
            
            
            
            # Get actual glucose data - reshape to match predicted_glucose shape
            actual_glucose = torch.tensor(gesture_data.test_x, dtype=torch.float32, device=device)  # [T, B, 120]
            actual_glucose_flat = actual_glucose.view(-1, actual_glucose.shape[-1])  # [T*B, 120]
            
            # predicted_glucose has shape [T, B] - we need to expand it to [T*B, 120] for comparison
            # For simplicity, we'll compare the mean glucose values
            predicted_glucose_mean = torch.mean(torch.mean(predicted_glucose, dim=0), dim=0)  # [B] - mean across time
            actual_glucose_mean = torch.mean(actual_glucose, dim=(0, 1))  # [B] - mean across time and features
            
            # Calculate RMSE on mean values
            mse = torch.mean((predicted_glucose_mean - actual_glucose_mean[:144]) ** 2)
            rmse = torch.sqrt(mse)
            
            print(f"RMSE (mean glucose): {rmse.item():.4f} mg/dL")
            print(f"MSE (mean glucose): {mse.item():.4f} (mg/dL)Ã‚Â²")
            
            
            # Calculate RMSE per sample for more detailed analysis
            sample_rmse = torch.abs(predicted_glucose_mean - actual_glucose_mean[:144])
            #pdb.set_trace()
            print(f"RMSE per sample: {sample_rmse.cpu().numpy()}")
            print(f"Mean RMSE per sample: {torch.mean(sample_rmse).item():.4f} mg/dL")
            print(f"Std RMSE per sample: {torch.std(sample_rmse).item():.4f} mg/dL")

        # Optional CSV with REAL learned parameters
        file_path = 'outputV2GPUV3_torch_medical.csv'
        columns = ['numID', 'test_loss', 'test_mard', 'rmse', 'kempt', 'kabs', 'f', 'Gb', 'SG', 'Vg', 'p2', 'SI', 'Ipb', 'alpha', 'kd', 'beta', 'Vi', 'ka2', 'ke', 'bolusD', 'r2']
        
        values = [numID, test_loss if best_valid_stats != (0,0,0,0,0,0,0,0) else 0.0,
                  test_lossV2 if best_valid_stats != (0,0,0,0,0,0,0,0) else 0.0,
                  rmse.item(), kempt, kabs, f, Gb, SG, Vg, p2, SI, Ipb, alpha, kd, beta, Vi, ka2, ke, bolusD, r2]
        if (test_loss if best_valid_stats != (0,0,0,0,0,0,0,0) else 100.0) < 40:
            file_exists = os.path.exists(file_path)
            with open(file_path, mode='a' if file_exists else 'w', newline='') as file:
                writer = csv.writer(file)
                if not file_exists:
                    writer.writerow(columns)
                writer.writerow(values)
            print(f"Values added to {'existing' if file_exists else 'new'} CSV file.")
            
            
            
# ============================
# ====== ADDED SECTION =======
# 5-min scenario evaluation from a 1-min CSV using lossFV2
# ============================

def _load_patient_bw_kg(num_id: int, default_bw: float = 76.37) -> float:
    """
    Load patient BW (kg) from training data: data/har/UCI HAR Dataset/trainSim/P{num_id}_BW.txt.
    If the file has multiple values, returns the mean. Falls back to default if missing.
    """
    import numpy as np, os
    bw_path = f"data/har/UCI HAR Dataset/trainSim/P{num_id}_BW.txt"
    if os.path.isfile(bw_path):
        try:
            bw_arr = np.loadtxt(bw_path)
            bw_val = float(np.mean(bw_arr))
            if np.isfinite(bw_val) and bw_val > 0:
                return bw_val
        except Exception:
            pass
    return float(default_bw)

def _downsample_1min_to_5min_df(df, col_glucose, col_meal, col_bolus, col_basal, col_u2ss=None):
    import numpy as np
    df = df.reset_index(drop=True)
    n = len(df)
    bin_id = np.arange(n) // 5
    agg = {
        col_meal: "sum",     # grams per 5 min
        col_bolus: "sum",    # units per 5 min
        col_basal: "mean",   # avg over 5 minutes
        col_glucose: "last"  # glucose at the END of bin
    }
    if col_u2ss is not None:
        agg[col_u2ss] = "mean"
    return df.groupby(bin_id).agg(agg).reset_index(drop=True)

def _run_csv_scenario_with_lossFV2(csv_path, out_csv=None, out_plot=None, bw_kg=None, num_id=None):

    """
    Reads a 1-min CSV containing columns: glucose, cho/meal, bolus, basal (and optional u2ss),
    downsamples to 5-min, uses first glucose value as initial state, then simulates with lossFV2
    and computes RMSE and MARD vs downsampled ground truth.
    """
    import pandas as pd
    import numpy as np
    import torch

    # Load CSV
    df = pd.read_csv(csv_path)
    
    
    
        # Determine BW (kg): CLI override > training file > default
    if bw_kg is None:
        if num_id is None:
            # fallback to global numID if caller didn't pass num_id
            try:
                from builtins import numID as _global_numID  # will fail; harmless
            except Exception:
                _global_numID = None
        else:
            _global_numID = num_id

        bw_kg = _load_patient_bw_kg(_global_numID if _global_numID is not None else 1, default_bw=76.37)

    print(f"[CSV Scenario] Using BW = {bw_kg:.2f} kg for scaling.")

    
    
    
    
    
    
    
    # Normalize column names
    norm_cols = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=norm_cols)

    # Drop label columns if present
    for label_col in ["basal_label", "cho_label", "meal_label", "bolus_label"]:
        if label_col in df.columns:
            df = df.drop(columns=[label_col])

    # Column resolution helpers
    def first_existing(names):
        for n in names:
            if n in df.columns:
                return n
        return None

    col_glucose = first_existing(["glucose", "bg", "sensor_glucose", "cgm"])
    col_meal   = first_existing(["cho", "meal", "carbs", "carbohydrates"])
    col_bolus  = first_existing(["bolus", "insulin_bolus", "bolus_units", "bolus_u"])
    col_basal  = first_existing(["basal", "basal_rate", "basal_u_per_min", "basal_units_per_min"])
    col_u2ss   = first_existing(["u2ss"])  # optional

    missing = []
    if col_glucose is None: missing.append("glucose")
    if col_meal   is None: missing.append("meal/cho")
    if col_bolus  is None: missing.append("bolus")
    if col_basal  is None: missing.append("basal")
    if missing:
        raise RuntimeError(f"Missing expected columns in CSV: {', '.join(missing)}. Found: {list(df.columns)}")

    # Ensure numeric
    for c in [col_glucose, col_meal, col_bolus, col_basal] + ([col_u2ss] if col_u2ss else []):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Save initial glucose from the original (1-min) stream
    initial_glucose = float(df.loc[0, col_glucose])

    # Downsample to 5-min
    df5 = _downsample_1min_to_5min_df(df, col_glucose, col_meal, col_bolus, col_basal, col_u2ss)

    # Build tensors in the shapes expected by Custom_CE_Loss.lossFV2
    gt_glucose = torch.tensor(df5[col_glucose].values, dtype=torch.float32, device=device).view(1,1,-1)
    meal_seq   = torch.tensor(df5[col_meal].values,   dtype=torch.float32, device=device).view(1,1,-1)*1000/bw_kg
    bolus_seq  = torch.tensor(df5[col_bolus].values,  dtype=torch.float32, device=device).view(1,1,-1)*1000/bw_kg
    basal_seq  = torch.tensor(df5[col_basal].values,  dtype=torch.float32, device=device).view(1,1,-1)*1000/bw_kg
    if col_u2ss and col_u2ss in df5.columns:
        u2ss_seq = torch.tensor(df5[col_u2ss].values, dtype=torch.float32, device=device).view(1,1,-1)
    else:
        u2ss_seq = torch.zeros_like(gt_glucose)

    # Use the first glucose as the initial value
    gt_glucose[..., 0] = initial_glucose
    mean_logits = torch.load(f"mean_logits_P{numID}.pt", map_location=device)  # shape [11]
    logits = mean_logits.view(1, 1, 11).to(device)           
    # Neutral parameter logits so your mapping uses baseline physiology
    #logits = torch.full((1,1,11), 0.5, dtype=torch.float32, device=device)

    # Dummy tensors (kept for signature parity)
    initIsc1 = torch.zeros_like(gt_glucose)
    initIsc2 = torch.zeros_like(gt_glucose)
    initIp   = torch.zeros_like(gt_glucose)
    BW_t     = torch.zeros_like(gt_glucose)
    if numID == 2:
        pdb.set_trace()
    # Reuse your Custom_CE_Loss class to get lossFV2 glucose traces
    with torch.no_grad():
        loss_obj = Custom_CE_Loss(
            labels=gt_glucose,
            logits=logits,
            insulin=bolus_seq,
            meal=meal_seq,
            basal=basal_seq,
            initIsc1=initIsc1,
            initIsc2=initIsc2,
            initIp=initIp,
            BW=BW_t,
            u2ss=u2ss_seq,
            option=2  # forward() would call lossFV2, but we'll call it directly below
        )
        G_sim = loss_obj.lossFV2().squeeze().detach().cpu().numpy()
    pdb.set_trace()
    # Align to simulator length (lossFV2 caps to 144 steps)
    L = len(G_sim)
    gt = gt_glucose.squeeze().detach().cpu().numpy()[:L]
    meal5  = meal_seq.squeeze().detach().cpu().numpy()[:L]
    bolus5 = bolus_seq.squeeze().detach().cpu().numpy()[:L]
    basal5 = basal_seq.squeeze().detach().cpu().numpy()[:L]

    # Metrics
    rmse = float(np.sqrt(np.mean((G_sim - gt) ** 2)))
    eps = 1e-6
    mask_valid = gt > 10.0
    mard = float(np.mean(np.abs(G_sim[mask_valid] - gt[mask_valid]) / (gt[mask_valid] + eps)) * 100.0)

    # Save CSV
    if out_csv is None:
        out_csv = "sim_vs_truth_5min.csv"
    out_df = pd.DataFrame({
        "step_5min": np.arange(L),
        "glucose_ground_truth": gt,
        "glucose_simulated": G_sim,
        "meal_cho_5min_sum": meal5,
        "bolus_units_5min_sum": bolus5,
        "basal_units_per_min_avg": basal5,
    })
    out_df.to_csv(out_csv, index=False)

    # Save plot
    if out_plot is None:
        out_plot = "glucose_sim_plot.png"
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(out_df["step_5min"], out_df["glucose_ground_truth"], label="Ground Truth")
        plt.plot(out_df["step_5min"], out_df["glucose_simulated"], label="Simulated")
        plt.xlabel("5-min Step")
        plt.ylabel("Glucose (mg/dL)")
        plt.title("Glucose: Ground Truth vs Simulated (5-min)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_plot)
        plt.close()
    except Exception as _plot_err:
        # plotting is optional; continue if headless environment
        pass

    print(f"[CSV Scenario] RMSE: {rmse:.2f} mg/dL | MARD: {mard:.2f}%")
    print(f"[CSV Scenario] Saved: {out_csv}")
    print(f"[CSV Scenario] Plot : {out_plot}")
    return rmse, mard, out_csv, out_plot

# ---- Extend CLI (adds only; does not change existing flags/behavior) ----



# ----------------------------
# Script entry
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',  default="lstm")
    parser.add_argument('--log',    default=1,   type=int)
    parser.add_argument('--size',   default=32,  type=int)
    parser.add_argument('--epochs', default=80,  type=int)
    parser.add_argument('--id',     default=1,   type=int)
    
    # Add optional flags for scenario evaluation
    parser.add_argument('--csv_scenario', type=str, default=None,
                        help="Path to 1-min CSV with columns glucose, cho/meal, bolus, basal (optional u2ss).")
    parser.add_argument('--csv_out', type=str, default=None,
                        help="Output CSV path for simulated vs truth (5-min).")
    parser.add_argument('--plot_out', type=str, default=None,
                        help="Output PNG path for simulated plot.")
                        
    parser.add_argument('--train', type=int, choices=[0, 1], default=None,
                    help="Training mode: omit flag to train; 1=always train; 0=train only if mean_logits for this patient is missing.")    
                    
    parser.add_argument('--bw', type=float, default=None,
                    help="Override body weight (kg) for scenario scaling. "
                         "Default: load P{id}_BW.txt from training data.")                                
                        
    args = parser.parse_args()

    numID = args.id

    # Get Nloop from pregnancy data
    preg_prefix = f"data/har/UCI HAR Dataset/trainSim/P{numID}_"
    test_x = np.loadtxt(preg_prefix + "glucose.txt")
    Nloop = test_x.shape[1]
    print(f"Nloop main {Nloop}")
    
    # Build data/model and train
    har_data = HarData(seq_len=16)
    model = HarModel(model_type=args.model, model_size=args.size)
    
    ml_path = f"mean_logits_P{numID}.pt"

    def _train_and_note():
        model.fit(har_data, epochs=args.epochs, log_period=args.log)
        print("PyTorch medical parameter estimation run finished.")
        # (Optional) sanity message if logits saved inside fit()
        if os.path.isfile(ml_path):
            print(f"Found {ml_path} after training.")
        else:
            print(f"Note: {ml_path} not found after training; ensure fit() saves tyMean2 there.")

    # Decide training behavior
    if args.train is None:
        # Flag omitted => train
        print("--train not specified: training.")
        _train_and_note()

    elif args.train == 1:
        # Always train
        print("--train 1: training unconditionally.")
        _train_and_note()

    else:  # args.train == 0
        # Train only if patient-specific mean_logits is missing
        if os.path.isfile(ml_path):
            print(f"--train 0 and {ml_path} exists: skipping training.")
            # You may still want the model weights loaded for other ops:
            model.restore()
            print("Checkpoint restore done (if available).")
        else:
            print(f"--train 0 but {ml_path} is missing: training now to produce it.")
            _train_and_note()
    
        #model.fit(har_data, epochs=args.epochs, log_period=args.log)
        
        
    print("PyTorch medical parameter estimation run finished.")
    
    
    
    
    

    if args.csv_scenario:
        _run_csv_scenario_with_lossFV2(
            args.csv_scenario,
            args.csv_out,
            args.plot_out,
            bw_kg=args.bw,      # may be None; loader handles fallback
            num_id=numID        # pass current patient ID so we load P{numID}_BW.txt
        )
        sys.exit(0)   

# RUN AS : python3 OnyiParamEstReplayGPU_updated_torch.py --model ltc --size 32 --epochs 80 --id 1

