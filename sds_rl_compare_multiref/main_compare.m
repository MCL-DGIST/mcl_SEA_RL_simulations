% =========================================================================
% Cascade Controller Comparison — multi-reference task
%
% References (random per episode, equal probability):
%   - sine      (f=1 Hz, A=0.3)
%   - step      (A random in [0.15, 0.30], signed)
%   - trapezoid (A random, rampa=0.3s, hold=2.0s)
%
% Outer loop: fixed PD (designed, not learned)
% Policy action (2-dim): [p1_norm, p2_norm]
%   PD_cascade : p1 = Kp_inner, p2 = Kd_inner
%   SDS_cascade: p1 = wn,       p2 = zeta
%
% Observation: standard 7-dim (no ref-type info exposed to policy)
% =========================================================================

clear; clc; close all;

%% ---- Plant ----
plant.Jm = 3.0956e-4;
plant.Jl = 2.5653e-4;
plant.Bm = 6.3513e-4;
plant.Bl = 1.5e-3;
plant.Ks = 1.2;

%% ---- Simulation ----
sim.dt             = 1e-3;
sim.policy_rate    = 50;
sim.ep_time        = 3.0;

% Sine reference (used when sine is selected)
sim.sine.f_fixed = 1.0;
sim.sine.A_fixed = 0.3;

% Observation scales
sim.obs_scales = [1.0; 20.0; 1.0; 20.0; 0.5; 2.0; 1.0];

% Reward scaling
sim.reward_scale = 10;

%% ---- FIXED OUTER PD ----
omega_outer = 30;
zeta_outer  = 0.7;
sim.Kp_outer = omega_outer^2 * plant.Jl;
sim.Kd_outer = 2 * zeta_outer * omega_outer * plant.Jl;

fprintf('Outer PD: Kp=%.4f, Kd=%.4f (omega=%.1f rad/s, zeta=%.2f)\n', ...
        sim.Kp_outer, sim.Kd_outer, omega_outer, zeta_outer);

%% ---- Controllers + training ----
controllers = {'PD_cascade', 'SDS_cascade'};
n_seeds     = 3;
n_episodes  = 300;   % multi-ref needs more episodes than single-ref

%% ---- Train ----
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
            sim_local.p2_range.mid  = (0.4+1.1)/2;      sim_local.p2_range.half = (1.1-0.4)/2;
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
plot_multiref_parameters(results, controllers);
plot_per_type_metrics(results, controllers);

%% ---- Save ----
save('rl_compare_multiref.mat', 'results', 'controllers', 'plant', 'sim');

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
