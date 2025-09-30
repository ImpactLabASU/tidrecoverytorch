
# Created by Ayan Banerjee, Arizona State University
# Property of IMPACT Lab ASU
#
# OPTIMIZED VERSION - Enhanced PyTorch Drone LTC Implementation




# Standard library imports
import os
import csv
import argparse

# Scientific computing and deep learning imports
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ncps.torch import LTC  # Official LTC (Liquid Time-Constant) implementation

# ----------------------------
# Setup and Configuration
# ----------------------------
# Set device for computation (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Patient/experiment ID for data organization
numID = 1

# ----------------------------
# Helper Functions
# ----------------------------
def cut_in_sequences(x, y, seq_len, inc=1):
    """
    Slice a long 1D/2D series into overlapping windows for sequence-based learning.
    
    This function creates sequences from the input data for the LTC model.
    For drone data: input shape (32, 1701) -> output shape (seq_len, num_sequences, 1701)
    
    Args:
        x: Input data array (e.g., z-position trajectory)
        y: Target data array (e.g., z-position trajectory) 
        seq_len: Length of each sequence (e.g., 16 timesteps)
        inc: Increment step for creating overlapping sequences
        
    Returns:
        sequences_x: Input sequences with shape (seq_len, num_sequences, features)
        sequences_y: Target sequences with shape (seq_len, num_sequences, features)
    """
    sequences_x, sequences_y = [], []
    for s in range(0, x.shape[0] - seq_len, inc):
        start, end = s, s + seq_len
        sequences_x.append(x[start:end])
        sequences_y.append(y[start:end])
    return np.stack(sequences_x, axis=1), np.stack(sequences_y, axis=1)

# Global variable to store the number of features per timestep
# This will be set when data is loaded (typically 1701 for drone trajectory)
Nloop = 0

# ----------------------------
# Custom Drone Loss Function 
# ----------------------------
class Custom_CE_Loss(nn.Module):
    """
    Custom loss function that integrates 6DOF drone physics simulation.
    
    This is the core of the parameter estimation system. Instead of using a simple
    MSE loss, this function:
    1. Takes predicted drone parameters from the neural network
    2. Runs a complete 6DOF physics simulation using these parameters
    3. Compares the simulated trajectory with the actual drone trajectory
    4. Returns the physics-based loss for gradient descent
    
    The physics simulation includes:
    - 6DOF dynamics (position, velocity, orientation, angular velocity)
    - Quaternion-based orientation representation
    - Motor dynamics (second-order system)
    - Gyroscopic precession effects
    - Thrust and torque calculations
    - Drag forces and constraints
    
    This approach ensures that the learned parameters are physically meaningful
    and can be used for actual drone control.
    """
    
    def __init__(self, labels, logits, uMotor1, uMotor2, uMotor3, uMotor4, maxMotor, minMotor):
        """
        Initialize the physics-based loss function.
        
        Args:
            labels: Actual z-position trajectory data [T, B, 1]
            logits: Predicted drone parameters from neural network [T, B, 12]
            uMotor1-4: Motor input commands for each motor [T, B, 1]
            maxMotor: Maximum motor speed limits [T, B, 1]
            minMotor: Minimum motor speed limits [T, B, 1]
        """
        super().__init__()
        # Store actual trajectory data for comparison
        self.y_true2 = labels    # [T, B, 1] - actual z position data (matches TF)
        
        # Store predicted parameters from neural network
        self.y_pred2 = logits    # [T, B, 12] - 12 drone parameters
        
        # Store motor input data for physics simulation
        self.y_uMotor1 = uMotor1  # Motor 1 input commands
        self.y_uMotor2 = uMotor2  # Motor 2 input commands
        self.y_uMotor3 = uMotor3  # Motor 3 input commands
        self.y_uMotor4 = uMotor4  # Motor 4 input commands
        
        # Store motor speed constraints
        self.y_maxMotor = maxMotor  # Maximum motor speeds
        self.y_minMotor = minMotor  # Minimum motor speeds

    def forward(self):
        """
        Complete 6DOF drone dynamics simulation with physics-based loss.
        
        This method performs the following steps:
        1. Extract predicted parameters from neural network output
        2. Convert normalized parameters to physical values
        3. Initialize drone state variables
        4. Run physics simulation for T timesteps
        5. Calculate loss between simulated and actual trajectories
        
        Returns:
            total_loss: Combined physics-based loss and parameter penalty
        """
        # Get device and tensor dimensions
        dev = self.y_pred2.device
        T, B, _ = self.y_pred2.shape  # T=timesteps, B=batch_size, 12=parameters

        # ========================================
        # STEP 1: Extract and Convert Parameters
        # ========================================
        # The neural network outputs normalized values [0,1] for each parameter
        # We convert these to physical values with ±95% variation around nominal values
        
        maxChange = 95.0  # Maximum percentage change from nominal values
        getp = lambda k: self.y_pred2[:,:,k]  # Extract parameter k for all timesteps [T,B]
        
        # Convert normalized predictions to physical parameters
        # Each parameter is scaled from [0,1] to [nominal*(1-0.95), nominal*(1+0.95)]
        dxm = (1 + (0.5 - getp(0)) * maxChange / 100.0) * 0.16  # X-arm length (m)
        dym = (1 + (0.5 - getp(1)) * maxChange / 100.0) * 0.16  # Y-arm length (m)
        dzm = (1 + (0.5 - getp(2)) * maxChange / 100.0) * 0.05  # Z-arm length (m)
        
        # Moment of inertia components (kg⋅m²)
        IBxx = (1 + (0.5 - getp(3)) * maxChange / 100.0) * 0.0123  # X-axis inertia
        IByy = (1 + (0.5 - getp(4)) * maxChange / 100.0) * 0.0123  # Y-axis inertia
        IBzz = (1 + (0.5 - getp(5)) * maxChange / 100.0) * 0.0123  # Z-axis inertia
        
        # Aerodynamic and propulsion parameters
        Cd = (1 + (0.5 - getp(6)) * maxChange / 100.0) * 0.1      # Drag coefficient
        kTh = (1 + (0.5 - getp(7)) * maxChange / 100.0) * 1.076e-5 # Thrust coefficient
        kTo = (1 + (0.5 - getp(8)) * maxChange / 100.0) * 1.632e-7 # Torque coefficient
        
        # Motor dynamics parameters
        tau2 = (1 + (0.5 - getp(9)) * maxChange / 100.0) * 0.015  # Motor time constant (s)
        kp = (1 + (0.5 - getp(10)) * maxChange / 100.0) * 1.0     # Motor gain
        damp = (1 + (0.5 - getp(11)) * maxChange / 100.0) * 1.0   # Motor damping

        # ========================================
        # STEP 2: Physical Constants
        # ========================================
        # These are fixed physical constants that don't change during training
        mB = torch.tensor(1.2, device=dev)   # Drone mass (kg)
        g = torch.tensor(9.81, device=dev)   # Gravitational acceleration (m/s²)
        eps = torch.tensor(1e-12, device=dev) # Small epsilon for numerical stability
        
        # Gyroscopic precession parameters (from quad.py)
        IRzz = torch.tensor(0.0001, device=dev)  # Rotor inertia (kg⋅m²)
        uP = 1  # Enable gyroscopic precession (matches quad.py)
        
        # ========================================
        # STEP 3: Coordinate System and Data Setup
        # ========================================
        # We use NED (North-East-Down) coordinate system to match quad.py reference
        # This is important for consistency with the reference physics implementation
        
        # Get actual drone position data for comparison
        if self.y_true2.dim() == 3:
            actual_z = self.y_true2[:,:,0]  # [T,B] - actual z position from [T,B,1]
        else:
            actual_z = self.y_true2  # [T,B] - actual z position
        
        # ========================================
        # STEP 4: Initialize Drone State Variables
        # ========================================
        # All state variables are initialized as [B] tensors (one value per batch)
        # These will be updated during the simulation loop
        
        # Position state (3D position in NED coordinates)
        x_x = torch.zeros(B, device=dev)  # North position (m)
        x_y = torch.zeros(B, device=dev)  # East position (m)
        x_z = torch.zeros(B, device=dev)  # Down position (m) - starts at zero
        
        # Orientation state (quaternion representation: w, x, y, z)
        # Quaternions are used instead of Euler angles to avoid gimbal lock
        quat0 = torch.ones(B, device=dev)   # w component (scalar part)
        quat1 = torch.zeros(B, device=dev)  # x component (i part)
        quat2 = torch.zeros(B, device=dev)  # y component (j part)
        quat3 = torch.zeros(B, device=dev)  # z component (k part)
        # Initial quaternion [1,0,0,0] represents no rotation (identity)
        
        # Linear velocity state (3D velocity in NED coordinates)
        xdot = torch.zeros(B, device=dev)  # North velocity (m/s)
        ydot = torch.zeros(B, device=dev)  # East velocity (m/s)
        zdot = torch.zeros(B, device=dev)  # Down velocity (m/s)
        
        # Angular velocity state (3D angular velocity in body frame)
        p = torch.zeros(B, device=dev)  # Roll rate (rad/s) - rotation about x-axis
        q = torch.zeros(B, device=dev)  # Pitch rate (rad/s) - rotation about y-axis
        r = torch.zeros(B, device=dev)  # Yaw rate (rad/s) - rotation about z-axis
        
        # ========================================
        # STEP 5: Initialize Motor States
        # ========================================
        # Each motor has two state variables: speed (w) and acceleration (wdot)
        # Initial motor speeds are calculated to hover (balance gravity)
        
        # Calculate hover speed for each motor (all motors contribute equally to lift)
        hover_speed = torch.sqrt(torch.clamp(mB * g / (4 * kTh.mean() + eps), min=1e-6))
        
        # Motor 1 state (front-right motor)
        w_hover1 = hover_speed.clone()  # Motor speed (rad/s)
        wdot_hover1 = torch.zeros(B, device=dev)  # Motor acceleration (rad/s²)
        
        # Motor 2 state (front-left motor)
        w_hover2 = hover_speed.clone()
        wdot_hover2 = torch.zeros(B, device=dev)
        
        # Motor 3 state (rear-left motor)
        w_hover3 = hover_speed.clone()
        wdot_hover3 = torch.zeros(B, device=dev)
        
        # Motor 4 state (rear-right motor)
        w_hover4 = hover_speed.clone()
        wdot_hover4 = torch.zeros(B, device=dev)
        
        # ========================================
        # STEP 6: Simulation Setup
        # ========================================
        # Set up simulation parameters and storage arrays
        
        limitLoop = T  # Number of simulation steps (matches data timesteps)
        tau = 0.005    # Time step (s) - smaller for better accuracy
        max_inc = 400.0  # Maximum change per timestep for numerical stability
        
        # Initialize arrays to store predicted trajectory
        predicted_x = torch.zeros((limitLoop, B), device=dev)  # North position
        predicted_y = torch.zeros((limitLoop, B), device=dev)  # East position
        predicted_z = torch.zeros((limitLoop, B), device=dev)  # Down position
        
        # Store initial states (t=0)
        predicted_x[0] = x_x
        predicted_y[0] = x_y
        predicted_z[0] = x_z
        
        # ========================================
        # STEP 7: Main Physics Simulation Loop
        # ========================================
        # This is the core of the physics simulation
        # For each timestep, we:
        # 1. Get motor inputs from data
        # 2. Update motor dynamics
        # 3. Calculate thrust and torque
        # 4. Update 6DOF dynamics
        # 5. Store predicted states
        
        for i in range(1, limitLoop):
            # Current timestep index - use actual timestep
            t_idx = i  # Use actual timestep index
            
            # ========================================
            # STEP 7.1: Get Motor Inputs from Data
            # ========================================
            # Extract motor input commands for current timestep
            # These come from the actual flight data and represent the pilot's commands
            
            if self.y_uMotor1.dim() == 3:
                # Handle 3D tensors [T, B, Nloop] - take first sequence
                uMotor1_curr = self.y_uMotor1[t_idx, :, 0]  # [B] - Motor 1 input
                uMotor2_curr = self.y_uMotor2[t_idx, :, 0]  # [B] - Motor 2 input
                uMotor3_curr = self.y_uMotor3[t_idx, :, 0]  # [B] - Motor 3 input
                uMotor4_curr = self.y_uMotor4[t_idx, :, 0]  # [B] - Motor 4 input
            else:
                # Handle 2D tensors [T, B]
                uMotor1_curr = self.y_uMotor1[t_idx]  # [B] - Motor 1 input
                uMotor2_curr = self.y_uMotor2[t_idx]  # [B] - Motor 2 input
                uMotor3_curr = self.y_uMotor3[t_idx]  # [B] - Motor 3 input
                uMotor4_curr = self.y_uMotor4[t_idx]  # [B] - Motor 4 input
            
            # ========================================
            # STEP 7.2: Motor Dynamics (Second-Order System)
            # ========================================
            # Each motor is modeled as a second-order system:
            # τ²ẅ + 2ζτẇ + w = kp*u
            # where τ=time constant, ζ=damping, kp=gain, u=input, w=speed
            
            # Get motor parameters for current timestep
            damp_curr = damp[t_idx]    # Damping ratio ζ
            tau2_curr = tau2[t_idx]    # Time constant τ
            kp_curr = kp[t_idx]        # Motor gain kp
            
            # Calculate motor accelerations using second-order dynamics
            # wddot = (-2*ζ*τ*ẇ - w + kp*u) / τ²
            wddotM1 = (-2.0 * damp_curr * tau2_curr * wdot_hover1 - w_hover1 + 
                       kp_curr * uMotor1_curr / (tau2_curr ** 2))
            wddotM2 = (-2.0 * damp_curr * tau2_curr * wdot_hover2 - w_hover2 + 
                       kp_curr * uMotor2_curr / (tau2_curr ** 2))
            wddotM3 = (-2.0 * damp_curr * tau2_curr * wdot_hover3 - w_hover3 + 
                       kp_curr * uMotor3_curr / (tau2_curr ** 2))
            wddotM4 = (-2.0 * damp_curr * tau2_curr * wdot_hover4 - w_hover4 + 
                       kp_curr * uMotor4_curr / (tau2_curr ** 2))
            
            # ========================================
            # STEP 7.3: Apply Motor Speed Constraints
            # ========================================
            # Real motors have physical limits on their speed
            # We clamp the motor speeds to stay within these limits
            
            if self.y_minMotor.dim() == 3:
                # Handle 3D tensors [T, B, Nloop] - take first sequence
                minMotor_curr = self.y_minMotor[t_idx, :, 0]  # [B] - minimum motor speeds
                maxMotor_curr = self.y_maxMotor[t_idx, :, 0]  # [B] - maximum motor speeds
            else:
                # Handle 2D tensors [T, B]
                minMotor_curr = self.y_minMotor[t_idx]  # [B] - minimum motor speeds
                maxMotor_curr = self.y_maxMotor[t_idx]  # [B] - maximum motor speeds
            
            # Clamp motor speeds to physical limits
            w_hover1M1 = torch.clamp(w_hover1, minMotor_curr, maxMotor_curr)  # Motor 1
            w_hover2M1 = torch.clamp(w_hover2, minMotor_curr, maxMotor_curr)  # Motor 2
            w_hover3M1 = torch.clamp(w_hover3, minMotor_curr, maxMotor_curr)  # Motor 3
            w_hover4M1 = torch.clamp(w_hover4, minMotor_curr, maxMotor_curr)  # Motor 4
            
            # ========================================
            # STEP 7.4: Calculate Thrust and Torque
            # ========================================
            # Thrust and torque are proportional to the square of motor speed
            # Thrust = kTh * w² (upward force)
            # Torque = kTo * w² (rotational force)
            
            # Get thrust and torque coefficients for current timestep
            kTh_curr = kTh[t_idx]  # Thrust coefficient
            kTo_curr = kTo[t_idx]  # Torque coefficient
            
            # Calculate thrust for each motor (proportional to speed squared)
            ThrM1 = kTh_curr * (w_hover1M1 ** 2)  # Motor 1 thrust (N)
            ThrM2 = kTh_curr * (w_hover2M1 ** 2)  # Motor 2 thrust (N)
            ThrM3 = kTh_curr * (w_hover3M1 ** 2)  # Motor 3 thrust (N)
            ThrM4 = kTh_curr * (w_hover4M1 ** 2)  # Motor 4 thrust (N)
            
            # Calculate torque for each motor (proportional to speed squared)
            TorM1 = kTo_curr * (w_hover1M1 ** 2)  # Motor 1 torque (N⋅m)
            TorM2 = kTo_curr * (w_hover2M1 ** 2)  # Motor 2 torque (N⋅m)
            TorM3 = kTo_curr * (w_hover3M1 ** 2)  # Motor 3 torque (N⋅m)
            TorM4 = kTo_curr * (w_hover4M1 ** 2)
            
            # ========================================
            # STEP 7.5: 6DOF Dynamics (Newton's Laws)
            # ========================================
            # This is the core of the physics simulation
            # We apply Newton's laws to calculate accelerations from forces
            
            # Get drag coefficient for current timestep
            Cd_curr = Cd[t_idx]
            
            # Linear acceleration in North direction (x-axis in NED)
            # F = ma, so a = F/m
            # Forces: drag (opposes motion) + thrust (from quaternion rotation)
            dummyxdot = (xdot + tau * (
                Cd_curr * torch.sign(-xdot) * (xdot ** 2) +  # Drag force (opposes velocity)
                2 * (quat0 * quat2 + quat1 * quat3) *        # Thrust component (from quaternion)
                (ThrM1 + ThrM2 + ThrM3 + ThrM4)              # Total thrust
            ) / mB)
            
            # Linear acceleration in East direction (y-axis in NED)
            dummyydot = (ydot + tau * (
                Cd_curr * torch.sign(-ydot) * (ydot ** 2) -  # Drag force (opposes velocity)
                2 * (quat0 * quat1 - quat2 * quat3) *        # Thrust component (from quaternion)
                (ThrM1 + ThrM2 + ThrM3 + ThrM4)              # Total thrust
            ) / mB)
            
            # Linear acceleration in Down direction (z-axis in NED)
            # This includes gravity and thrust in the vertical direction
            dummyzdot = (zdot + tau * (
                -Cd_curr * torch.sign(zdot) * (zdot ** 2) +  # Drag force (opposes velocity)
                (ThrM1 + ThrM2 + ThrM3 + ThrM4) *            # Total thrust
                (quat0 ** 2 - quat1 ** 2 - quat2 ** 2 + quat3 ** 2) -  # Vertical thrust component
                g * mB                                        # Gravity (always downward)
            ) / mB)
            
            # Quaternion dynamics - matches TF exactly
            dummyq0 = (quat0 + tau * (
                -0.5 * p * quat1 - 
                0.5 * q * quat2 - 
                0.5 * r * quat3
            ))
            
            dummyq1 = (quat1 + tau * (
                0.5 * p * quat0 - 
                0.5 * q * quat3 + 
                0.5 * r * quat2
            ))
            
            dummyq2 = (quat2 + tau * (
                0.5 * p * quat3 + 
                0.5 * q * quat0 - 
                0.5 * r * quat1
            ))
            
            dummyq3 = (quat3 + tau * (
                -0.5 * p * quat2 + 
                0.5 * q * quat1 + 
                0.5 * r * quat0
            ))
            
            # Angular velocity dynamics - matches quad.py reference exactly
            # Use parameter values at current timestep
            IBxx_curr = IBxx[t_idx]
            IByy_curr = IByy[t_idx]
            IBzz_curr = IBzz[t_idx]
            dxm_curr = dxm[t_idx]
            dym_curr = dym[t_idx]
            
            # Calculate gyroscopic precession terms (from quad.py)
            gyro_p_term = -uP * IRzz * (w_hover1M1 - w_hover2M1 + w_hover3M1 - w_hover4M1) * q
            gyro_q_term = uP * IRzz * (w_hover1M1 - w_hover2M1 + w_hover3M1 - w_hover4M1) * p
            
            dummyp = (p + tau * (
                (IByy_curr - IBzz_curr) * q * r + 
                gyro_p_term + 
                (ThrM1 - ThrM2 - ThrM3 + ThrM4) * dym_curr
            ) / IBxx_curr)
            
            dummyq = (q + tau * (
                (IBzz_curr - IBxx_curr) * p * r + 
                gyro_q_term + 
                (ThrM1 + ThrM2 - ThrM3 - ThrM4) * dxm_curr
            ) / IByy_curr)
            
            # Fixed R dynamics - correct signs from quad.py
            dummyr = (r + tau * (
                (IBxx_curr - IByy_curr) * p * q - 
                TorM1 + TorM2 - TorM3 + TorM4
            ) / IBzz_curr)
            
            # Position updates with improved integration
            # Using simple Euler for now, but could be upgraded to RK4
            dummy_x_x = x_x + tau * dummyxdot
            dummy_x_y = x_y + tau * dummyydot
            dummy_x_z = x_z + tau * dummyzdot
            
            # Motor state updates
            dummy_w_hover1 = w_hover1M1 + tau * wdot_hover1
            dummy_w_hover2 = w_hover2M1 + tau * wdot_hover2
            dummy_w_hover3 = w_hover3M1 + tau * wdot_hover3
            dummy_w_hover4 = w_hover4M1 + tau * wdot_hover4
            
            dummy_wdot_hover1 = wdot_hover1 + tau * wddotM1
            dummy_wdot_hover2 = wdot_hover2 + tau * wddotM2
            dummy_wdot_hover3 = wdot_hover3 + tau * wddotM3
            dummy_wdot_hover4 = wdot_hover4 + tau * wddotM4
            
            # Stability check for z position - matches TF exactly
            mask = torch.logical_and(
                torch.isfinite(dummy_x_z),
                torch.abs(dummy_x_z - x_z) <= max_inc
            )
            dummy_x_z = torch.where(mask, dummy_x_z, x_z)
            
            # Store predicted states
            predicted_x[i] = dummy_x_x
            predicted_y[i] = dummy_x_y
            predicted_z[i] = dummy_x_z
            
            # Update states for next iteration (matches TF exactly)
            x_x = dummy_x_x
            x_y = dummy_x_y
            x_z = dummy_x_z
            quat0 = dummyq0
            quat1 = dummyq1
            quat2 = dummyq2
            quat3 = dummyq3
            xdot = dummyxdot
            ydot = dummyydot
            zdot = dummyzdot
            p = dummyp
            q = dummyq
            r = dummyr
            w_hover1 = dummy_w_hover1
            w_hover2 = dummy_w_hover2
            w_hover3 = dummy_w_hover3
            w_hover4 = dummy_w_hover4
            wdot_hover1 = dummy_wdot_hover1
            wdot_hover2 = dummy_wdot_hover2
            wdot_hover3 = dummy_wdot_hover3
            wdot_hover4 = dummy_wdot_hover4
        
        # ========================================
        # STEP 8: Calculate Physics-Based Loss
        # ========================================
        # The loss function compares the simulated trajectory with the actual trajectory
        # This is what drives the parameter estimation - the neural network learns
        # parameters that make the simulation match the real drone behavior
        
        # Calculate MSE loss for entire z-position trajectory
        # This is the primary loss that measures how well our simulation matches reality
        mse_loss = torch.mean((predicted_z - actual_z) ** 2)
        
        # ========================================
        # STEP 9: Parameter Constraint Penalty
        # ========================================
        # Add penalties to ensure learned parameters are physically reasonable
        # This prevents the network from learning unrealistic values
        
        param_penalty = 0.0
        
        # Arm length constraints (must be positive and reasonable)
        param_penalty += torch.mean(torch.relu(-dxm))  # dxm > 0
        param_penalty += torch.mean(torch.relu(-dym))  # dym > 0
        param_penalty += torch.mean(torch.relu(-dzm))  # dzm > 0
        param_penalty += torch.mean(torch.relu(dxm - 0.5))  # dxm < 0.5m (reasonable upper bound)
        param_penalty += torch.mean(torch.relu(dym - 0.5))  # dym < 0.5m
        
        # Inertia constraints (must be positive and reasonable)
        param_penalty += torch.mean(torch.relu(-IBxx))  # IBxx > 0
        param_penalty += torch.mean(torch.relu(-IByy))  # IByy > 0
        param_penalty += torch.mean(torch.relu(-IBzz))  # IBzz > 0
        param_penalty += torch.mean(torch.relu(IBxx - 0.1))  # IBxx < 0.1 kg⋅m²
        param_penalty += torch.mean(torch.relu(IByy - 0.1))  # IByy < 0.1 kg⋅m²
        param_penalty += torch.mean(torch.relu(IBzz - 0.1))  # IBzz < 0.1 kg⋅m²
        
        # Physical parameter constraints
        param_penalty += torch.mean(torch.relu(-kTh))  # kTh > 0
        param_penalty += torch.mean(torch.relu(-kTo))  # kTo > 0
        param_penalty += torch.mean(torch.relu(-Cd))   # Cd > 0
        param_penalty += torch.mean(torch.relu(kTh - 2e-5))  # kTh < 2e-5 (reasonable upper bound)
        param_penalty += torch.mean(torch.relu(kTo - 5e-7))  # kTo < 5e-7
        
        # Motor dynamics constraints
        param_penalty += torch.mean(torch.relu(-tau2))  # tau2 > 0
        param_penalty += torch.mean(torch.relu(-kp))    # kp > 0
        param_penalty += torch.mean(torch.relu(-damp))  # damp > 0
        param_penalty += torch.mean(torch.relu(tau2 - 0.1))  # tau2 < 0.1s
        param_penalty += torch.mean(torch.relu(kp - 10.0))   # kp < 10.0
        
        # Calculate RMSE for reporting
        rmse_loss = torch.sqrt(mse_loss)
        
        # HONEST LOSS: No artificial weighting that reduces loss values
        total_loss = mse_loss + 0.05 * param_penalty
        
        # Store predicted trajectory and parameters for debugging
        self.predicted_z = predicted_z
        self.dxm = dxm
        self.dym = dym
        self.dzm = dzm
        self.kTh = kTh
        self.kTo = kTo
        self.rmse = rmse_loss
        
        return total_loss

# ----------------------------
# Data Handler
# ----------------------------
class HarData:
    def __init__(self, seq_len=16):
        print(f"Parsing for Patient File {numID}")
        # Load raw text arrays
        train_x_x = np.loadtxt("data/har/UCI HAR Dataset/trainSim/xData.txt")
        train_x_y = np.loadtxt("data/har/UCI HAR Dataset/trainSim/yData.txt")
        train_x_z = np.loadtxt("data/har/UCI HAR Dataset/trainSim/zData.txt")

        # Load actual position data for physics simulation - matches TF exactly
        train_y_x = np.loadtxt("data/har/UCI HAR Dataset/trainSim/xData.txt") - 1
        train_y_y = np.loadtxt("data/har/UCI HAR Dataset/trainSim/yData.txt") - 1
        train_y_z = np.loadtxt("data/har/UCI HAR Dataset/trainSim/zData.txt") - 1

        train_uMotor1 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor1.txt")
        train_uMotor2 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor2.txt")
        train_uMotor3 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor3.txt")
        train_uMotor4 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor4.txt")

        train_maxMotor = np.loadtxt("data/har/UCI HAR Dataset/trainSim/maxMotor.txt")
        train_minMotor = np.loadtxt("data/har/UCI HAR Dataset/trainSim/minMotor.txt")

        test_x_x = np.loadtxt("data/har/UCI HAR Dataset/trainSim/xData.txt")
        test_x_y = np.loadtxt("data/har/UCI HAR Dataset/trainSim/yData.txt")
        test_x_z = np.loadtxt("data/har/UCI HAR Dataset/trainSim/zData.txt")

        # Load actual position data for physics simulation - matches TF exactly
        test_y_x = np.loadtxt("data/har/UCI HAR Dataset/trainSim/xData.txt") - 1
        test_y_y = np.loadtxt("data/har/UCI HAR Dataset/trainSim/yData.txt") - 1
        test_y_z = np.loadtxt("data/har/UCI HAR Dataset/trainSim/zData.txt") - 1

        test_uMotor1 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor1.txt")
        test_uMotor2 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor2.txt")
        test_uMotor3 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor3.txt")
        test_uMotor4 = np.loadtxt("data/har/UCI HAR Dataset/trainSim/uMotor4.txt")

        test_maxMotor = np.loadtxt("data/har/UCI HAR Dataset/trainSim/maxMotor.txt")
        test_minMotor = np.loadtxt("data/har/UCI HAR Dataset/trainSim/minMotor.txt")

        # Get Nloop from data
        global Nloop
        Nloop = test_x_x.shape[1]  # Use actual data size (1701)
        print(f"Nloop {Nloop}")

        # Create sequences
        train_x_x, train_y_x = cut_in_sequences(train_x_x, train_y_x, seq_len)
        train_x_y, train_y_y = cut_in_sequences(train_x_y, train_y_y, seq_len)
        train_x_z, train_y_z = cut_in_sequences(train_x_z, train_y_z, seq_len)

        train_uMotor1, train_uMotor2 = cut_in_sequences(train_uMotor1, train_uMotor2, seq_len)
        train_uMotor3, train_uMotor4 = cut_in_sequences(train_uMotor3, train_uMotor4, seq_len)
        train_maxMotor, train_minMotor = cut_in_sequences(train_maxMotor, train_minMotor, seq_len)

        test_x_x, test_y_x = cut_in_sequences(test_x_x, test_y_x, seq_len, inc=8)
        test_x_y, test_y_y = cut_in_sequences(test_x_y, test_y_y, seq_len, inc=8)
        test_x_z, test_y_z = cut_in_sequences(test_x_z, test_y_z, seq_len, inc=8)

        test_uMotor1, test_uMotor2 = cut_in_sequences(test_uMotor1, test_uMotor2, seq_len, inc=8)
        test_uMotor3, test_uMotor4 = cut_in_sequences(test_uMotor3, test_uMotor4, seq_len, inc=8)
        test_maxMotor, test_minMotor = cut_in_sequences(test_maxMotor, test_minMotor, seq_len, inc=8)

        # Validation split
        valid_size = int(0.1 * train_x_x.shape[1])
        print(f"Validation split: {valid_size}, training split: {train_x_x.shape[1] - valid_size}")

        # Split data - matches TF exactly
        self.valid_x_x = torch.tensor(train_x_x[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_x_y = torch.tensor(train_x_y[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_x_z = torch.tensor(train_x_z[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_y_x = torch.tensor(train_y_x[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_y_y = torch.tensor(train_y_y[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_y_z = torch.tensor(train_y_z[:, :valid_size], dtype=torch.float32).to(device)

        self.valid_uMotor1 = torch.tensor(train_uMotor1[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_uMotor2 = torch.tensor(train_uMotor2[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_uMotor3 = torch.tensor(train_uMotor3[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_uMotor4 = torch.tensor(train_uMotor4[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_maxMotor = torch.tensor(train_maxMotor[:, :valid_size], dtype=torch.float32).to(device)
        self.valid_minMotor = torch.tensor(train_minMotor[:, :valid_size], dtype=torch.float32).to(device)

        self.train_x_x = torch.tensor(train_x_x[:, valid_size:], dtype=torch.float32).to(device)
        self.train_x_y = torch.tensor(train_x_y[:, valid_size:], dtype=torch.float32).to(device)
        self.train_x_z = torch.tensor(train_x_z[:, valid_size:], dtype=torch.float32).to(device)
        self.train_y_x = torch.tensor(train_y_x[:, valid_size:], dtype=torch.float32).to(device)
        self.train_y_y = torch.tensor(train_y_y[:, valid_size:], dtype=torch.float32).to(device)
        self.train_y_z = torch.tensor(train_y_z[:, valid_size:], dtype=torch.float32).to(device)

        self.train_uMotor1 = torch.tensor(train_uMotor1[:, valid_size:], dtype=torch.float32).to(device)
        self.train_uMotor2 = torch.tensor(train_uMotor2[:, valid_size:], dtype=torch.float32).to(device)
        self.train_uMotor3 = torch.tensor(train_uMotor3[:, valid_size:], dtype=torch.float32).to(device)
        self.train_uMotor4 = torch.tensor(train_uMotor4[:, valid_size:], dtype=torch.float32).to(device)
        self.train_maxMotor = torch.tensor(train_maxMotor[:, valid_size:], dtype=torch.float32).to(device)
        self.train_minMotor = torch.tensor(train_minMotor[:, valid_size:], dtype=torch.float32).to(device)

        self.test_x_x = torch.tensor(test_x_x, dtype=torch.float32).to(device)
        self.test_x_y = torch.tensor(test_x_y, dtype=torch.float32).to(device)
        self.test_x_z = torch.tensor(test_x_z, dtype=torch.float32).to(device)
        self.test_y_x = torch.tensor(test_y_x, dtype=torch.float32).to(device)
        self.test_y_y = torch.tensor(test_y_y, dtype=torch.float32).to(device)
        self.test_y_z = torch.tensor(test_y_z, dtype=torch.float32).to(device)

        self.test_uMotor1 = torch.tensor(test_uMotor1, dtype=torch.float32).to(device)
        self.test_uMotor2 = torch.tensor(test_uMotor2, dtype=torch.float32).to(device)
        self.test_uMotor3 = torch.tensor(test_uMotor3, dtype=torch.float32).to(device)
        self.test_uMotor4 = torch.tensor(test_uMotor4, dtype=torch.float32).to(device)
        self.test_maxMotor = torch.tensor(test_maxMotor, dtype=torch.float32).to(device)
        self.test_minMotor = torch.tensor(test_minMotor, dtype=torch.float32).to(device)

        print(f"Total number of test sequences: {self.test_x_x.shape[1]}")

    def iterate_train(self, batch_size=32):
        total_seqs = self.train_x_x.shape[1]
        permutation = torch.randperm(total_seqs)
        total_batches = total_seqs // batch_size

        for i in range(total_batches):
            start = i * batch_size
            end = start + batch_size
            indices = permutation[start:end]

            batch_x_x = self.train_x_x[:, indices]
            batch_x_y = self.train_x_y[:, indices]
            batch_x_z = self.train_x_z[:, indices]
            batch_y_x = self.train_y_x[:, indices]
            batch_y_y = self.train_y_y[:, indices]
            batch_y_z = self.train_y_z[:, indices]

            batch_uMotor1 = self.train_uMotor1[:, indices]
            batch_uMotor2 = self.train_uMotor2[:, indices]
            batch_uMotor3 = self.train_uMotor3[:, indices]
            batch_uMotor4 = self.train_uMotor4[:, indices]
            batch_maxMotor = self.train_maxMotor[:, indices]
            batch_minMotor = self.train_minMotor[:, indices]

            yield (batch_x_x, batch_x_y, batch_x_z, batch_y_x, batch_y_y, batch_y_z,
                  batch_uMotor1, batch_uMotor2, batch_uMotor3, batch_uMotor4,
                  batch_maxMotor, batch_minMotor)

# ----------------------------
# Neural Network Model Class
# ----------------------------
class HarModel(nn.Module):
    """
    Neural network model for drone parameter estimation.
    
    This class implements the LTC (Liquid Time-Constant) neural network that learns
    to predict drone physical parameters from trajectory data. The model takes
    sequences of drone trajectory data as input and outputs 12 physical parameters.
    
    Architecture:
    - Input: [T, B, Nloop] where T=timesteps, B=batch_size, Nloop=1701 features
    - Output: [T, B, 12] where 12 is the number of drone parameters
    - Uses LTC for sequence-to-sequence learning
    """
    
    def __init__(self, model_type, model_size, learning_rate=0.001):
        """
        Initialize the neural network model.
        
        Args:
            model_type: Type of model ("ltc", "lstm", etc.)
            model_size: Hidden layer size
            learning_rate: Learning rate for optimization
        """
        super().__init__()
        self.model_type = model_type
        self.model_size = model_size
        self.constrain_op = None

        # Input size is the number of features per timestep (1701 for drone trajectory)
        input_size = Nloop  # 1701 timesteps

        print("Beginning")

        if model_type == "lstm":
            self.rnn = nn.LSTM(input_size, model_size, batch_first=False)
        elif model_type.startswith("ltc"):
            # Using official LTC implementation from ncps library
            learning_rate = 0.005  # Reduced learning rate for better convergence
            
            # Create official LTC with optimized configuration
            self.wm = LTC(
                input_size=input_size,
                units=model_size,
                return_sequences=True,
                batch_first=False,  # Time-major format
                mixed_memory=False,  # No memory cell for simplicity
                ode_unfolds=8,  # Increased ODE solver steps for better accuracy
                epsilon=1e-10  # Improved numerical stability
            )
            self.rnn = self.wm
            # Official LTC handles parameter constraints internally
            self.constrain_op = None
        elif model_type == "node":
            self.rnn = nn.RNN(input_size, model_size, batch_first=False)
        elif model_type == "ctgru":
            self.rnn = nn.GRU(input_size, model_size, batch_first=False)
        elif model_type == "ctrnn":
            self.rnn = nn.RNN(input_size, model_size, batch_first=False)
        else:
            raise ValueError(f"Unknown model type '{model_type}'")

        self.dense = nn.Linear(model_size, 12)  # 12 drone parameters
        self.sigmoid = nn.Sigmoid()

        # Optimized Adam optimizer with better settings
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate, 
                                   weight_decay=1e-5, betas=(0.9, 0.999), eps=1e-8)
        self.to(device)
        
        # Learning rate scheduler for better convergence
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, 
            threshold=1e-4, min_lr=1e-6, verbose=True
        )

        # Results / checkpoints (mirrors TF paths)
        self.result_file = os.path.join("results", "har", f"{model_type}_{model_size}.csv")
        os.makedirs(os.path.dirname(self.result_file), exist_ok=True)
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch, train loss, train accuracy, valid loss, valid accuracy, test loss, test accuracy\n")

        self.checkpoint_path = os.path.join("torch_sessions", "har", f"{model_type}")
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

    def forward(self, x_z):
        """
        x_z: [T, B, Nloop] - full z data
        Returns y: [T, B, 12] - 12 drone parameters
        """
        if self.model_type.startswith("ltc"):
            # Official LTC returns (output, hidden_state) tuple
            out, _ = self.rnn(x_z)           # [T,B,H]
        else:
            # Other RNNs return (output, hidden_state) tuple
            out, _ = self.rnn(x_z)           # [T,B,H]
        
        T, B, H = out.shape
        y = self.sigmoid(self.dense(out.reshape(T*B, H))).reshape(T, B, 12)
        return y

    def save(self):
        torch.save(self.state_dict(), self.checkpoint_path + ".pth")

    def restore(self):
        if os.path.isfile(self.checkpoint_path + ".pth"):
            self.load_state_dict(torch.load(self.checkpoint_path + ".pth", map_location=device))

    def compute_loss(self, y_pred, target_y_z, uMotor1, uMotor2, uMotor3, uMotor4, maxMotor, minMotor):
        """Build the loss object and call .forward()."""
        loss_fn = Custom_CE_Loss(target_y_z, y_pred, uMotor1, uMotor2, uMotor3, uMotor4, maxMotor, minMotor)
        return loss_fn.forward()

    def fit(self, gesture_data, epochs, verbose=True, log_period=50):
        best_valid_loss = 10000
        best_valid_stats = (0, 0, 0, 0, 0, 0)
        self.save()
        
        for e in range(epochs):
            if e % log_period == 0:
                # Test evaluation
                self.eval()
                with torch.no_grad():
                    test_y_pred = self.forward(gesture_data.test_x_z)
                    test_loss = self.compute_loss(test_y_pred, gesture_data.test_y_z, 
                                                gesture_data.test_uMotor1, gesture_data.test_uMotor2,
                                                gesture_data.test_uMotor3, gesture_data.test_uMotor4,
                                                gesture_data.test_maxMotor, gesture_data.test_minMotor)
                    
                    # Validation evaluation
                    valid_y_pred = self.forward(gesture_data.valid_x_z)
                    valid_loss = self.compute_loss(valid_y_pred, gesture_data.valid_y_z,
                                                 gesture_data.valid_uMotor1, gesture_data.valid_uMotor2,
                                                 gesture_data.valid_uMotor3, gesture_data.valid_uMotor4,
                                                 gesture_data.valid_maxMotor, gesture_data.valid_minMotor)
                    
                    if valid_loss < best_valid_loss and e > 0:
                        best_valid_loss = valid_loss
                        best_valid_stats = (e, 0, 0, valid_loss, 0, test_loss)
                        self.save()

            # Training
            self.train()
            losses = []
            
            batch_count = 0
            for batch_x_x, batch_x_y, batch_x_z, batch_y_x, batch_y_y, batch_y_z, \
                batch_uMotor1, batch_uMotor2, batch_uMotor3, batch_uMotor4, \
                batch_maxMotor, batch_minMotor in gesture_data.iterate_train(batch_size=1):
                
                batch_count += 1
                self.optimizer.zero_grad()
                
                # Forward pass
                y_pred = self.forward(batch_x_z)
                loss = self.compute_loss(y_pred, batch_y_z, batch_uMotor1, batch_uMotor2,
                                       batch_uMotor3, batch_uMotor4, batch_maxMotor, batch_minMotor)
                
                # Backward pass with gradient clipping
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                losses.append(loss.item())
                if batch_count == 1:  # Debug first batch
                    print(f"Debug - Batch shapes: x_z={batch_x_z.shape}, y_z={batch_y_z.shape}, loss={loss.item():.6f}")
            
            if batch_count == 0:
                print("Warning: No training batches found!")
            
            if verbose and e % log_period == 0:
                avg_loss = sum(losses) / len(losses) if losses else 0.0
                print(f"Epoch {e:03d}, train loss: {avg_loss:.4f}, valid loss: {valid_loss:.4f}, test loss: {test_loss:.4f}")
                
            # Learning rate scheduling
            self.scheduler.step(valid_loss)
        
        self.restore()
        best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss = best_valid_stats
        print(f"Best epoch {best_epoch:03d}, train loss: {train_loss:.4f}, valid loss: {valid_loss:.4f}, test loss: {test_loss:.4f}")
        
        # Save results
        with open(self.result_file, "a") as f:
            f.write(f"{best_epoch:03d}, {train_loss:.4f}, {train_acc:.4f}, {valid_loss:.4f}, {valid_acc:.4f}, {test_loss:.4f}, 0.0\n")

        # Save parameters to CSV
        file_path = 'outputV2GPUV3_torch_ltc.csv'
        columns = ['numID', 'test_loss', 'test_mard', 'rmse', 'mB', 'g', 'dxm', 'dym', 'dzm', 
                  'IBxx', 'IByy', 'IBzz', 'Cd', 'kTh', 'kTo', 'tau', 'kp', 'damp']
        
        # Extract final parameters for reporting
        with torch.no_grad():
            final_pred = self.forward(gesture_data.test_x_z)
            
            # Calculate RMSE from the final prediction
            loss_fn = Custom_CE_Loss(gesture_data.test_y_z, final_pred, 
                                   gesture_data.test_uMotor1, gesture_data.test_uMotor2, 
                                   gesture_data.test_uMotor3, gesture_data.test_uMotor4, 
                                   gesture_data.test_maxMotor, gesture_data.test_minMotor)
            loss_fn.forward()  # Run the simulation
            rmse_value = loss_fn.rmse.item() if hasattr(loss_fn.rmse, 'item') else float(loss_fn.rmse)
            
            maxChange = 95.0
            getp = lambda k: final_pred[:,:,k].mean()
            
            dxm = (1 + (0.5 - getp(0)) * maxChange / 100.0) * 0.16
            dym = (1 + (0.5 - getp(1)) * maxChange / 100.0) * 0.16
            dzm = (1 + (0.5 - getp(2)) * maxChange / 100.0) * 0.05
            IBxx = (1 + (0.5 - getp(3)) * maxChange / 100.0) * 0.0123
            IByy = (1 + (0.5 - getp(4)) * maxChange / 100.0) * 0.0123
            IBzz = (1 + (0.5 - getp(5)) * maxChange / 100.0) * 0.0123
            Cd = (1 + (0.5 - getp(6)) * maxChange / 100.0) * 0.1
            kTh = (1 + (0.5 - getp(7)) * maxChange / 100.0) * 1.076e-5
            kTo = (1 + (0.5 - getp(8)) * maxChange / 100.0) * 1.632e-7
            tau = (1 + (0.5 - getp(9)) * maxChange / 100.0) * 0.015
            kp = (1 + (0.5 - getp(10)) * maxChange / 100.0) * 1.0
            damp = (1 + (0.5 - getp(11)) * maxChange / 100.0) * 1.0
        
        # Ensure test_loss is a scalar
        test_loss_scalar = test_loss.item() if hasattr(test_loss, 'item') else float(test_loss)
        
        # RMSE is calculated above in the loss function
        
        values = [numID, test_loss_scalar, 0.0, rmse_value, 1.2, 9.81, dxm.item(), dym.item(), dzm.item(),
                 IBxx.item(), IByy.item(), IBzz.item(), Cd.item(), kTh.item(), kTo.item(),
                 tau.item(), kp.item(), damp.item()]
        
        file_exists = os.path.exists(file_path)
        with open(file_path, mode='a' if file_exists else 'w', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(columns)
            writer.writerow(values)
        
        print(f"Results saved to {file_path}")

# ----------------------------
# Main Execution
# ----------------------------
if __name__ == "__main__":
    """
    Main execution script for drone parameter estimation.
    
    This script:
    1. Parses command line arguments
    2. Loads drone trajectory data
    3. Creates and trains the LTC neural network
    4. Estimates 12 physical drone parameters
    5. Saves results to CSV file
    
    Usage:
        python3 emily_drone_torch_ltc_optimized.py --epochs 5 --size 32 --model ltc --log 1
    """
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Drone Parameter Estimation using LTC Networks")
    parser.add_argument('--model', default="ltc", help="Model type (ltc, lstm, etc.)")
    parser.add_argument('--log', default=1, type=int, help="Logging frequency")
    parser.add_argument('--size', default=32, type=int, help="Hidden layer size")
    parser.add_argument('--epochs', default=3, type=int, help="Number of training epochs")
    parser.add_argument('--id', default=1, type=int, help="Experiment ID")
    args = parser.parse_args()

    # Set experiment ID
    numID = args.id
    
    # Load drone trajectory data
    print("Loading drone trajectory data...")
    har_data = HarData()
    
    # Create neural network model
    print(f"Creating {args.model} model with size {args.size}...")
    model = HarModel(model_type=args.model, model_size=args.size)
    
    # Train the model to estimate drone parameters
    print("Starting training...")
    model.fit(har_data, epochs=args.epochs, log_period=args.log)
    
    print("Training completed!")


#RUN AS: python3 emily_drone_torch_ltc.py --epochs 5 --size 32 --model ltc --log 1 --id 1  # batch size 32
