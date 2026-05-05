# Graph Report - .  (2026-04-29)

## Corpus Check
- Large corpus: 63 files · ~533,278 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder, or use --no-semantic to run AST-only.

## Summary
- 736 nodes · 1862 edges · 45 communities detected
- Extraction: 44% EXTRACTED · 56% INFERRED · 0% AMBIGUOUS · INFERRED: 1036 edges (avg confidence: 0.57)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_BaseAviary Core Methods|BaseAviary Core Methods]]
- [[_COMMUNITY_Physics & Dynamics Engine|Physics & Dynamics Engine]]
- [[_COMMUNITY_MIST Training Pipeline|MIST Training Pipeline]]
- [[_COMMUNITY_Observation & Info Loop|Observation & Info Loop]]
- [[_COMMUNITY_Module Index & Base Classes|Module Index & Base Classes]]
- [[_COMMUNITY_Baseline Analysis & Policy|Baseline Analysis & Policy]]
- [[_COMMUNITY_Simulation Visualization|Simulation Visualization]]
- [[_COMMUNITY_BetaAviary Betaflight SITL|BetaAviary Betaflight SITL]]
- [[_COMMUNITY_Control Abstractions|Control Abstractions]]
- [[_COMMUNITY_Drone State & Sensing|Drone State & Sensing]]
- [[_COMMUNITY_Physics Model Suite|Physics Model Suite]]
- [[_COMMUNITY_MIST Documentation|MIST Documentation]]
- [[_COMMUNITY_Training Script Pipeline|Training Script Pipeline]]
- [[_COMMUNITY_Environment Validation|Environment Validation]]
- [[_COMMUNITY_Training Comparison|Training Comparison]]
- [[_COMMUNITY_RL Training & References|RL Training & References]]
- [[_COMMUNITY_Velocity PID Example|Velocity PID Example]]
- [[_COMMUNITY_Build Tests|Build Tests]]
- [[_COMMUNITY_MRAC Adaptive Law|MRAC Adaptive Law]]
- [[_COMMUNITY_Package Init|Package Init]]
- [[_COMMUNITY_Force Allocator Rationale|Force Allocator Rationale]]
- [[_COMMUNITY_Utils Init|Utils Init]]
- [[_COMMUNITY_Envs Init|Envs Init]]
- [[_COMMUNITY_Examples Init|Examples Init]]
- [[_COMMUNITY_Debug Script|Debug Script]]
- [[_COMMUNITY_Import Test|Import Test]]
- [[_COMMUNITY_PID Test|PID Test]]
- [[_COMMUNITY_Velocity PID Test|Velocity PID Test]]
- [[_COMMUNITY_Downwash Test|Downwash Test]]
- [[_COMMUNITY_RL Learn Test|RL Learn Test]]
- [[_COMMUNITY_Logger Log|Logger Log]]
- [[_COMMUNITY_Logger Plot|Logger Plot]]
- [[_COMMUNITY_RL Preprocess Action|RL Preprocess Action]]
- [[_COMMUNITY_Payload Env Registration|Payload Env Registration]]
- [[_COMMUNITY_CTBR Body Rate Control|CTBR Body Rate Control]]
- [[_COMMUNITY_Drone Image Capture|Drone Image Capture]]
- [[_COMMUNITY_Next Step Calculation|Next Step Calculation]]
- [[_COMMUNITY_CtrlAviary Action Space|CtrlAviary Action Space]]
- [[_COMMUNITY_CtrlAviary Preprocess|CtrlAviary Preprocess]]
- [[_COMMUNITY_MultiHover Termination|MultiHover Termination]]
- [[_COMMUNITY_BetaAviary Preprocess|BetaAviary Preprocess]]
- [[_COMMUNITY_Payload Reward|Payload Reward]]
- [[_COMMUNITY_PyBullet Debug|PyBullet Debug]]
- [[_COMMUNITY_Simple Start Docs|Simple Start Docs]]
- [[_COMMUNITY_Start Here Docs|Start Here Docs]]

## God Nodes (most connected - your core abstractions)
1. `DroneModel` - 205 edges
2. `Physics` - 177 edges
3. `BaseAviary` - 112 edges
4. `ActionType` - 78 edges
5. `ObservationType` - 78 edges
6. `MISTPayloadAviary` - 59 edges
7. `ImageType` - 45 edges
8. `CFAviary` - 45 edges
9. `DSLPIDControl` - 42 edges
10. `BaseRLAviary` - 39 edges

## Surprising Connections (you probably didn't know these)
- `CTBRControl` --semantically_similar_to--> `DSLPIDControl`  [INFERRED] [semantically similar]
  gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py → gym-pybullet-drones/gym_pybullet_drones/control/DSLPIDControl.py
- `Base class for control.      Implements `__init__()`, `reset(), and interface `c` --uses--> `DroneModel`  [INFERRED]
  gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py → gym-pybullet-drones/gym_pybullet_drones/utils/enums.py
- `Common control classes __init__ method.          Parameters         ----------` --uses--> `DroneModel`  [INFERRED]
  gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py → gym-pybullet-drones/gym_pybullet_drones/utils/enums.py
- `Reset the control classes.          A general use counter is set to zero.` --uses--> `DroneModel`  [INFERRED]
  gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py → gym-pybullet-drones/gym_pybullet_drones/utils/enums.py
- `Interface method using `computeControl`.          It can be used to compute a co` --uses--> `DroneModel`  [INFERRED]
  gym-pybullet-drones/gym_pybullet_drones/control/CTBRControl.py → gym-pybullet-drones/gym_pybullet_drones/utils/enums.py

## Hyperedges (group relationships)
- **MIST Context-Conditioned Force Allocation Pipeline** — contextencoder_contextencoder, forceallocator_effectivenesscoeff, forceallocator_contextconditionedforce [INFERRED 0.92]
- **Drone Controller Hierarchy (BaseControl -> DSLPIDControl/MRAC/CTBRControl)** — basecontrol_basecontrol, dslpidcontrol_dslpidcontrol, mrac_mrac, ctbrcontrol_ctbrcontrol [EXTRACTED 1.00]
- **RL Environment Action-Observation Loop (BaseRLAviary, ActionType, ObservationType)** — basерlaviary_basерlaviary, enums_actiontype, enums_observationtype, baseрlaviary_preprocessaction [INFERRED 0.85]
- **MIST Payload Wrench Computation Pipeline** — mistpayloadaviary_computegraspmatrix, mistpayloadaviary_computepayloadwrench, mistpayloadaviary_computeresidual [EXTRACTED 0.95]
- **Baseline vs MIST Training and Analysis Flow** — baseline_training_baselinepolicy, mist_pipeline_main, analyze_results_main [EXTRACTED 0.90]
- **BaseAviary Physics Model Suite** — baseaviary_physics, baseaviary_groundeffect, baseaviary_drag, baseaviary_downwash [EXTRACTED 0.95]
- **MIST Training Pipeline: mist_pipeline.py + ContextEncoder + ForceAllocator + MISTMetaLearner** — mist_pipeline_script, mist_readme_context_conditioned, mist_quickref_grasp_matrix, mist_quickref_health_states [EXTRACTED 0.95]
- **Overnight Training Ecosystem: overnight_training + baseline_training + mist_pipeline + analyze_results** — overnight_training_script, train_comparison_script, baseline_training_script, mist_pipeline_script, analyze_results_script [EXTRACTED 1.00]
- **Failure Scenario Evaluation: 7 configs × Baseline + MIST approaches × Multiple metrics** — submission_complete_failure_scenarios, submission_complete_baseline_arch, submission_complete_mist_arch, overnight_readme_metrics [EXTRACTED 0.90]

## Communities

### Community 0 - "BaseAviary Core Methods"
Cohesion: 0.05
Nodes (105): Returns the action space of the environment.          Must be implemented in a s, Returns the observation space of the environment.          Must be implemented i, Returns the current observation of the environment.          Must be implemented, Pre-processes the action passed to `.step()` into motors' RPMs.          Must be, Computes the current reward value(s).          Must be implemented in a subclass, Computes the current terminated value(s).          Must be implemented in a subc, Computes the current truncated value(s).          Must be implemented in a subcl, Computes the current info dict(s).          Must be implemented in a subclass. (+97 more)

### Community 1 - "Physics & Dynamics Engine"
Cohesion: 0.03
Nodes (46): BaseAviary, BaseAviary._parseURDFParameters, Base class for "drone aviary" Gym environments., Explicit dynamics implementation.          Based on code written at the Dynamic, CFAviary, _get_quaternion_from_euler(), Resets the firmware_wrapper object.          Todo:             * Add support for, Multi-drone environment class for use of BetaFlight controller. (+38 more)

### Community 2 - "MIST Training Pipeline"
Cohesion: 0.04
Nodes (63): test_baseline, ContextDecoderLoss, ContextEncoder, ContextEncoder.infer_health_state, Latent Context Embedding z_t, Context encoder for inferring agent health states from trajectory history.  Uses, GRU-based context encoder for inferring agent health states.          Maps traje, Infer health states from trajectory history.                  Parameters (+55 more)

### Community 3 - "Observation & Info Loop"
Cohesion: 0.05
Nodes (52): BaseAviary._getDroneStateVector, Interface method using `computeControl`.          It can be used to compute a co, collect_baseline_data(), main(), test_baseline(), train_baseline(), beta-presets-bak.txt - Betaflight SITL PID Configuration Backup, Betaflight SITL PID Gains (p/i/d/f per axis) (+44 more)

### Community 4 - "Module Index & Base Classes"
Cohesion: 0.05
Nodes (33): BaseAviary, BaseControl, BaseControl, Abstract method to compute the control action for a single drone.          It mu, Sets the coefficients of a PID controller.          This method throws an error, Reads a parameter from a drone's URDF file.          This method is nothing more, Common control classes __init__ method.          Parameters         ----------, Reset the control classes.          A general use counter is set to zero. (+25 more)

### Community 5 - "Baseline Analysis & Policy"
Cohesion: 0.08
Nodes (30): load_results(), main(), Load results from a directory., BaselinePolicy, collect_baseline_data, train_baseline (behavioral cloning), Behavioral Cloning (baseline without failure detection), MIST Meta-Learning Pipeline (4-phase) (+22 more)

### Community 6 - "Simulation Visualization"
Cohesion: 0.08
Nodes (35): 3D Simulation Viewport / Camera View, Checkered Floor Plane (Ground Plane), Drone Control Output (RPM & Body Rates), Drone State Time-Series (Position & Velocity), Multi-Drone Formation Flight, gym-pybullet-drones Framework, gym-pybullet-drones RL Environment, Helix Formation Flight GIF (+27 more)

### Community 7 - "BetaAviary Betaflight SITL"
Cohesion: 0.09
Nodes (12): BetaAviary, Multi-drone environment class for use of BetaFlight controller., Returns the action space of the environment.          Returns         -------, Returns the observation space of the environment.          Returns         -----, Returns the current observation of the environment.          For the value of th, Pre-processes the action passed to `.step()` into motors' RPMs.          Clips a, Computes the current reward value(s).          Unused as this subclass is not me, Computes the current terminated value(s).          Unused as this subclass is no (+4 more)

### Community 8 - "Control Abstractions"
Cohesion: 0.11
Nodes (13): BaseControl.computeControl (abstract), BaseControl.computeControlFromState, BaseControl._getURDFParameter, Control + Betaflight.   Setup ----- Use script `gym_pybullet_drones/assets/clone, CTBRControl, Abstract method to compute the control action for a single drone.          It mu, Base class for control.      Implements `__init__()`, `reset(), and interface `c, Sets the coefficients of a PID controller.          This method throws an error (+5 more)

### Community 9 - "Drone State & Sensing"
Cohesion: 0.12
Nodes (6): Returns the state vector of the n-th drone.          Parameters         --------, Returns camera captures from the n-th drone POV.          Parameters         ---, BaseRLAviary, HoverAviary, Gymnasium Environment Registration, MultiHoverAviary

### Community 10 - "Physics Model Suite"
Cohesion: 0.1
Nodes (21): BaseAviary._downwash, BaseAviary._drag, BaseAviary._dynamics (explicit dynamics), BaseAviary._groundEffect, BaseAviary._housekeeping, BaseAviary._physics (PyBullet physics), BaseAviary.reset, BaseAviary.step (+13 more)

### Community 11 - "MIST Documentation"
Cohesion: 0.12
Nodes (21): FILES_CREATED.md - MIST Framework Implementation Summary, MIST Framework Component Inventory - 14 Files, ~3500 LOC, MIST_QUICKREF.md - One-Page MIST Framework Quick Reference, Effectiveness Coefficients alpha_i Scaling Grasp Matrix, Grasp Matrix G: Maps Drone Forces to Payload Wrench W=Gu, Health States Concept: 0=Nominal, 1=Degraded, 2=Failed, Residual Dynamics r = W_observed - W_predicted, Attainable Wrench Set (AWS) - Force Generation Capability Set (+13 more)

### Community 12 - "Training Script Pipeline"
Cohesion: 0.14
Nodes (19): analyze_results.py - Baseline vs MIST Results Comparison, baseline_training.py - Feedforward Baseline Policy Training, collect_baseline_data() - Baseline Data Collection Call, direct_runner.py main() - Direct Training Launcher, MISTArgs - Mock Args Class for MIST Pipeline, test_baseline() - Baseline Policy Testing Call, train_baseline() - Baseline Policy Training Call, mist_pipeline.py - Full MIST Training and Testing Pipeline (+11 more)

### Community 13 - "Environment Validation"
Cohesion: 0.24
Nodes (11): check_environment(), check_files(), check_imports(), check_python(), check_space(), main(), Check Python version., Check required packages. (+3 more)

### Community 14 - "Training Comparison"
Cohesion: 0.52
Nodes (6): get_timestamp(), main(), Get formatted timestamp., Run baseline training., run_baseline(), run_mist()

### Community 15 - "RL Training & References"
Cohesion: 0.29
Nodes (7): PPO - Proximal Policy Optimization via stable-baselines3, IROS 2021 Paper Citation - Panerati et al. Learning to Fly, gym-pybullet-drones README - Main Repository Documentation, Flightmare Quadrotor Simulator - Song et al. 2020, Neural Lander - Shi et al. 2019, PyBullet Quickstart Guide - Coumans and Bai 2023, Stable Baselines3 Reference - Raffin et al. 2019

### Community 16 - "Velocity PID Example"
Cohesion: 0.67
Nodes (3): pid_velocity.py run() - Velocity Control Example, TARGET_VEL - Multi-Drone Velocity Waypoint Array, VelocityAviary - Velocity-Input Multi-Drone Environment

### Community 17 - "Build Tests"
Cohesion: 1.0
Nodes (0): 

### Community 18 - "MRAC Adaptive Law"
Cohesion: 1.0
Nodes (2): MRAC Adaptive Law (Kx, Kr update), MRAC._compute_K (LQR/pole placement)

### Community 19 - "Package Init"
Cohesion: 1.0
Nodes (0): 

### Community 20 - "Force Allocator Rationale"
Cohesion: 1.0
Nodes (1): Gravitational acceleration.

### Community 21 - "Utils Init"
Cohesion: 1.0
Nodes (0): 

### Community 22 - "Envs Init"
Cohesion: 1.0
Nodes (0): 

### Community 23 - "Examples Init"
Cohesion: 1.0
Nodes (0): 

### Community 24 - "Debug Script"
Cohesion: 1.0
Nodes (0): 

### Community 25 - "Import Test"
Cohesion: 1.0
Nodes (1): test_imports (test_build)

### Community 26 - "PID Test"
Cohesion: 1.0
Nodes (1): test_pid (test_examples)

### Community 27 - "Velocity PID Test"
Cohesion: 1.0
Nodes (1): test_pid_velocity (test_examples)

### Community 28 - "Downwash Test"
Cohesion: 1.0
Nodes (1): test_downwash (test_examples)

### Community 29 - "RL Learn Test"
Cohesion: 1.0
Nodes (1): test_learn (test_examples)

### Community 30 - "Logger Log"
Cohesion: 1.0
Nodes (1): Logger.log

### Community 31 - "Logger Plot"
Cohesion: 1.0
Nodes (1): Logger.plot

### Community 32 - "RL Preprocess Action"
Cohesion: 1.0
Nodes (1): BaseRLAviary._preprocessAction

### Community 33 - "Payload Env Registration"
Cohesion: 1.0
Nodes (1): PayloadAviary (registered env)

### Community 34 - "CTBR Body Rate Control"
Cohesion: 1.0
Nodes (1): CTBRControl Body Rate Control

### Community 35 - "Drone Image Capture"
Cohesion: 1.0
Nodes (1): BaseAviary._getDroneImages

### Community 36 - "Next Step Calculation"
Cohesion: 1.0
Nodes (1): BaseAviary._calculateNextStep

### Community 37 - "CtrlAviary Action Space"
Cohesion: 1.0
Nodes (1): CtrlAviary._actionSpace (RPM-based)

### Community 38 - "CtrlAviary Preprocess"
Cohesion: 1.0
Nodes (1): CtrlAviary._preprocessAction

### Community 39 - "MultiHover Termination"
Cohesion: 1.0
Nodes (1): MultiHoverAviary._computeTerminated

### Community 40 - "BetaAviary Preprocess"
Cohesion: 1.0
Nodes (1): BetaAviary._preprocessAction (SITL motor mapping)

### Community 41 - "Payload Reward"
Cohesion: 1.0
Nodes (1): PayloadAviary._computeReward (cooperative transport)

### Community 42 - "PyBullet Debug"
Cohesion: 1.0
Nodes (1): debug (raw PyBullet URDF debug script)

### Community 43 - "Simple Start Docs"
Cohesion: 1.0
Nodes (1): SIMPLE_START.txt - Quick Start Commands for Overnight Training

### Community 44 - "Start Here Docs"
Cohesion: 1.0
Nodes (1): START_HERE.txt - Bug Fix Context and Execution Guide

## Knowledge Gaps
- **128 isolated node(s):** `Force allocation solver for cooperative payload transport.  Solves the optimizat`, `Solves context-conditioned force allocation problem.`, `Initialize force allocation solver.                  Parameters         --------`, `Solve force allocation problem.                  Minimizes: ||G*u - W_des||²_Q +`, `Convert stacked force vector to per-drone forces and torques.                  P` (+123 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Build Tests`** (2 nodes): `test_build.py`, `test_imports()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `MRAC Adaptive Law`** (2 nodes): `MRAC Adaptive Law (Kx, Kr update)`, `MRAC._compute_K (LQR/pole placement)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Package Init`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Force Allocator Rationale`** (1 nodes): `Gravitational acceleration.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Utils Init`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Envs Init`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Examples Init`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Debug Script`** (1 nodes): `debug.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Import Test`** (1 nodes): `test_imports (test_build)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `PID Test`** (1 nodes): `test_pid (test_examples)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Velocity PID Test`** (1 nodes): `test_pid_velocity (test_examples)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Downwash Test`** (1 nodes): `test_downwash (test_examples)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `RL Learn Test`** (1 nodes): `test_learn (test_examples)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Logger Log`** (1 nodes): `Logger.log`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Logger Plot`** (1 nodes): `Logger.plot`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `RL Preprocess Action`** (1 nodes): `BaseRLAviary._preprocessAction`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Payload Env Registration`** (1 nodes): `PayloadAviary (registered env)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `CTBR Body Rate Control`** (1 nodes): `CTBRControl Body Rate Control`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Drone Image Capture`** (1 nodes): `BaseAviary._getDroneImages`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Next Step Calculation`** (1 nodes): `BaseAviary._calculateNextStep`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `CtrlAviary Action Space`** (1 nodes): `CtrlAviary._actionSpace (RPM-based)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `CtrlAviary Preprocess`** (1 nodes): `CtrlAviary._preprocessAction`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `MultiHover Termination`** (1 nodes): `MultiHoverAviary._computeTerminated`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `BetaAviary Preprocess`** (1 nodes): `BetaAviary._preprocessAction (SITL motor mapping)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Payload Reward`** (1 nodes): `PayloadAviary._computeReward (cooperative transport)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `PyBullet Debug`** (1 nodes): `debug (raw PyBullet URDF debug script)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Simple Start Docs`** (1 nodes): `SIMPLE_START.txt - Quick Start Commands for Overnight Training`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Start Here Docs`** (1 nodes): `START_HERE.txt - Bug Fix Context and Execution Guide`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DroneModel` connect `BaseAviary Core Methods` to `Physics & Dynamics Engine`, `MIST Training Pipeline`, `Observation & Info Loop`, `Module Index & Base Classes`, `Baseline Analysis & Policy`, `BetaAviary Betaflight SITL`, `Control Abstractions`, `Drone State & Sensing`?**
  _High betweenness centrality (0.256) - this node is a cross-community bridge._
- **Why does `Physics` connect `BaseAviary Core Methods` to `Physics & Dynamics Engine`, `MIST Training Pipeline`, `Observation & Info Loop`, `Module Index & Base Classes`, `Baseline Analysis & Policy`, `BetaAviary Betaflight SITL`, `Control Abstractions`, `Drone State & Sensing`?**
  _High betweenness centrality (0.146) - this node is a cross-community bridge._
- **Why does `MISTPayloadAviary` connect `MIST Training Pipeline` to `BaseAviary Core Methods`, `Physics Model Suite`, `Observation & Info Loop`, `Baseline Analysis & Policy`?**
  _High betweenness centrality (0.125) - this node is a cross-community bridge._
- **Are the 196 inferred relationships involving `DroneModel` (e.g. with `CTBRControl` and `Base class for control.      Implements `__init__()`, `reset(), and interface `c`) actually correct?**
  _`DroneModel` has 196 INFERRED edges - model-reasoned connections that need verification._
- **Are the 171 inferred relationships involving `Physics` (e.g. with `Multi-drone environment class for high-level planning.` and `Initialization of an aviary environment for or high-level planning.          Par`) actually correct?**
  _`Physics` has 171 INFERRED edges - model-reasoned connections that need verification._
- **Are the 72 inferred relationships involving `BaseAviary` (e.g. with `VelocityAviary` and `Multi-drone environment class for high-level planning.`) actually correct?**
  _`BaseAviary` has 72 INFERRED edges - model-reasoned connections that need verification._
- **Are the 73 inferred relationships involving `ActionType` (e.g. with `Single agent RL problem: hover at position.` and `Initialization of a single agent RL environment.          Using the generic sing`) actually correct?**
  _`ActionType` has 73 INFERRED edges - model-reasoned connections that need verification._