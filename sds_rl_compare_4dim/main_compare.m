% =========================================================================
% Cascade Controller Comparison — 4-dim action, multi-reference
%
% Action (4-dim): [Kp_out_norm, Kd_out_norm, p1_norm, p2_norm]
%   Policy learns both outer PD gains AND inner loop params.
%
% References (random per episode): sine, step, trapezoid
% q_des from external reference generator (multi-ref task)
% =========================================================================

clear; clc; close all;

%% ---- Plant ----
plant.Jm = 3.0956e-4;
plant.Jl = 2.5653e-4;
plant.Bm = 6.3513e-4;
plant.Bl = 1.5e-3;
plant.Ks = 2.2;

%% ---- Simulation ----
sim.dt             = 1e-3;
sim.policy_rate    = 50;
sim.ep_time        = 3.0;

sim.sine.f_fixed = 5.0;
sim.sine.A_fixed = 0.3;

sim.obs_scales = [1.0; 20.0; 1.0; 20.0; 0.5; 2.0; 1.0];
sim.reward_scale = 3;

%% ---- Outer PD parameter ranges (NOW LEARNED) ----
% Outer omega range: [10, 50] rad/s → Kp_out = omega^2 * Jl
% Outer zeta range: [0.3, 1.2]
omega_out_lo = 5;    omega_out_hi = 60;
zeta_out_lo  = 0.3;   zeta_out_hi  = 1.7;

Kp_out_lo = omega_out_lo^2 * plant.Jl;
Kp_out_hi = omega_out_hi^2 * plant.Jl;
% Kd range uses middle omega for representative coupling
Kd_out_lo = 2 * zeta_out_lo * omega_out_lo * plant.Jl;
Kd_out_hi = 2 * zeta_out_hi * omega_out_hi * plant.Jl;

sim.Kp_out_range.mid  = (Kp_out_lo + Kp_out_hi) / 2;
sim.Kp_out_range.half = (Kp_out_hi - Kp_out_lo) / 2;
sim.Kd_out_range.mid  = (Kd_out_lo + Kd_out_hi) / 2;
sim.Kd_out_range.half = (Kd_out_hi - Kd_out_lo) / 2;

% Rate limits — outer can change moderately fast
sim.Kp_out_rate = 0.05;   % per policy step
sim.Kd_out_rate = 0.002;

fprintf('Outer ranges: Kp in [%.3f, %.3f], Kd in [%.4f, %.4f]\n', ...
        Kp_out_lo, Kp_out_hi, Kd_out_lo, Kd_out_hi);
fprintf('  (omega_out in [%.0f, %.0f] rad/s, zeta_out in [%.1f, %.1f])\n', ...
        omega_out_lo, omega_out_hi, zeta_out_lo, zeta_out_hi);

%% ---- Training ----
controllers = {'PD_cascade', 'SDS_cascade'};
n_seeds     = 3;
n_episodes  = 400;   % 4-dim action needs more

results = struct();

for c = 1:length(controllers)
    ctrl_name = controllers{c};
    sim_local = sim;
    
    switch ctrl_name
        case 'PD_cascade'
            sim_local.p1_range.mid  = (3+28)/2;         sim_local.p1_range.half = (28-3)/2;
            sim_local.p2_range.mid  = (0.025+0.21)/2;   sim_local.p2_range.half = (0.21-0.025)/2;
            sim_local.p1_rate = 4.0;
            sim_local.p2_rate = 0.013;
        case 'SDS_cascade'
            sim_local.p1_range.mid  = (100+300)/2;      sim_local.p1_range.half = (300-100)/2;
            sim_local.p2_range.mid  = (0.3+1.7)/2;      sim_local.p2_range.half = (1.7-0.3)/2;
            sim_local.p1_rate = 20;
            sim_local.p2_rate = 0.1;
    end
    
    res = train_multiseed(plant, sim_local, ctrl_name, n_seeds, n_episodes);
    
    agent_seed1 = res.final_agents{1};
    env_eval    = create_sea_env(plant, sim_local, ctrl_name);
    [m_seed1, traj_seed1] = evaluate_policy(agent_seed1, env_eval, plant, sim_local, 3);
    res.traj_seed1       = traj_seed1;
    res.metrics_per_type = m_seed1.per_type;
    res.sim_used         = sim_local;
    
    results.(ctrl_name) = res;
end

%% ---- Plots ----
plot_learning_curves_multiseed(results, controllers);
plot_multiref_trajectories(results, controllers);
plot_multiref_parameters_4dim(results, controllers);
plot_per_type_metrics(results, controllers);

%% ---- Save ----
save('rl_compare_4dim.mat', 'results', 'controllers', 'plant', 'sim');

%% ---- Summary ----
fprintf('\n==== Overall Summary ====\n');
fprintf('%-15s | Reward | NTE\n', 'Controller');
fprintf('%s\n', repmat('-', 1, 45));
for c = 1:length(controllers)
    name = controllers{c};
    m = results.(name).metrics_per_seed;
    rm = mean([m.total_reward]);  rs = std([m.total_reward]);
    nm = mean([m.NTE]);           ns = std([m.NTE]);
    fprintf('%-15s | %6.3f±%5.3f | %.3f±%.3f\n', name, rm, rs, nm, ns);
end

fprintf('\n==== Per-reference-type (seed 1) ====\n');
fprintf('%-15s | %-10s | Reward | NTE\n', 'Controller', 'Ref type');
fprintf('%s\n', repmat('-', 1, 60));
for c = 1:length(controllers)
    name = controllers{c};
    pt = results.(name).metrics_per_type;
    ref_types = fieldnames(pt);
    for i = 1:length(ref_types)
        rt = ref_types{i};
        fprintf('%-15s | %-10s | %6.3f | %.3f\n', name, rt, ...
                pt.(rt).reward_mean, pt.(rt).NTE_mean);
    end
end
