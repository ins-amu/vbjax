# Visual Search Model Diagrams

This document illustrates the restarted Whole-Brain CT-MHSA Visual Search Agent:
1. Two-stream retina (`24x24` fovea + `8x8` coordinate-augmented periphery),
2. Paper-faithful cortical microcircuit (frozen `W_K, W_V`, per-region learned `W_Q, W_Y`, error-gated `delta_rule=1`),
3. Variational positive connectome over the 38-region Right Hemisphere connectome with KL shrinkage prior, and
4. Pure on-policy RL (zero oracle labels during training).

## 1. Whole-Brain Network Architecture

```mermaid
flowchart TD
    subgraph Inputs
        Fovea["Foveal Crop (24x24x3, Gated Zero When Empty)"]
        Periph["Coarse Periphery (8x8x15 Retinotopic PointNet)"]
        Pos["Eye Position (x, y)"]
        Task["Task Cue (Color x Shape)"]
    end

    subgraph Brain["Right-Hemisphere Brain Network (38 Regions)"]
        direction TB
        rV1["rV1 (idx=35: Visual Entry)"]
        rTCI["rTCI (idx=31: Ventral What Stream)"]
        rPCIP["rPCIP (idx=14: Position / Dorsal)"]
        rPFC["rPFCDL (idx=18: Task Cue & Executive)"]
        rFEF["rFEF (idx=7: Saccade Actor)"]
        rCCA["rCCA (idx=3: Critic Value)"]
        Conn["Variational Positive Connectome C >= 0 + Delays"]
    end

    subgraph Outputs
        Saccade["Gaussian Policy (mu, log_std) -> Saccade"]
        Class["2-Class Orientation Logits (Horiz vs Vert)"]
        Value["State Value V(s)"]
    end

    Fovea --> rV1
    Periph --> rV1
    Pos --> rPCIP
    Task --> rPFC

    rV1 <--> Conn
    rTCI <--> Conn
    rPCIP <--> Conn
    rPFC <--> Conn
    rFEF <--> Conn
    rCCA <--> Conn

    rFEF --> Saccade
    rTCI --> Class
    rPFC --> Class
    rCCA --> Value
```

## 2. Active Search & Pure-RL Loop

```mermaid
sequenceDiagram
    participant Env as Environment (128x128 Zero-Leakage)
    participant Brain as CT-MHSA Brain Model
    participant Policy as FEF Gaussian Policy

    Note over Env: Start at (0,0) empty center (0 foveal pixels)
    loop For T Saccades (e.g. T=6)
        Env->>Brain: Foveal 24x24 crop + 8x8 periphery + pos + task
        Brain->>Brain: Settle 10 micro-steps (dt=5ms) with delayed C_sample
        Brain-->>Policy: Saccade mean mu_t, logits_t, value_t
        Policy->>Env: Sample action_t (stop_gradient) -> pos_{t+1}
    end
    Env->>Brain: Final fixation patch at pos_T
    Brain-->>Env: Final logits_T, value_T
    Note over Brain: Epistemic info-gain + terminal reward -> GAE Policy Gradient
```

## 3. Diagnostic Probes (Post-Training Only)

```mermaid
flowchart LR
    P0["Probe 0: Verify 0 Step-0 fovea & 0 peripheral bar leakage"] --> PA["Probe A: Forced Empty -> Distractor -> Target -> Empty"]
    PA --> PB["Probe B: Cue-Conditioned FEF Vector Field"]
    PB --> PC["Set-Size Generalization (N=1,2,4,8) & Connectome Posterior SNR"]
```
