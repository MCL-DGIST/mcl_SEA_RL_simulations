% =========================================================================
% Cascade Controller Comparison — fixed outer PD, learned inner params
%
% Outer loop (fixed, designed):
%   u_ref = Kp_outer * (q_target - q_l) + Kd_outer * (qdot_target - qdot_l)
%
% Policy action (2-dim): [p1_norm, p2_norm]
%   PD_cascade : p1 = Kp_inner, p2 = Kd_inner
%   SDS_cascade: p1 = wn,       p2 = zeta
%
% Policy only tunes inner loop. Outer is hand-designed.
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

% Sine reference
sim.sine.f_fixed = 1.0;    % Hz — safely below plant resonance (~13 Hz)
sim.sine.A_fixed = 0.3;    % rad

% Observation scales
% obs = [q_m, qdot_m, q_l, qdot_l, q_target, qdot_target, e_q] / scales
% qdot_target peak ~ A*2*pi*f = 0.3*2*pi*1 = 1.88 → scale 2 fine
sim.obs_scales = [1.0; 20.0; 1.0; 20.0; 0.5; 2.0; 1.0];

% Reward scaling
sim.reward_scale = 10;

%% ---- FIXED OUTER PD (hand-designed) ----
% Design for outer bandwidth ~30 rad/s, critical damping zeta=0.7
% omega_out = sqrt(Kp_outer / Jl)  →  Kp_outer = omega^2 * Jl
% Kd_outer = 2 * zeta * omega_out * Jl
omega_outer = 60;     % rad/s (~4.8 Hz)
zeta_outer  = 0.7;
sim.Kp_outer = omega_outer^2 * plant.Jl;
sim.Kd_outer = 2 * zeta_outer * omega_outer * plant.Jl;

fprintf('Outer PD: Kp=%.4f, Kd=%.4f (omega=%.1f rad/s, zeta=%.2f)\n', ...
        sim.Kp_outer, sim.Kd_outer, omega_outer, zeta_outer);

%% ---- Controllers + training ----
controllers = {'PD_cascade', 'SDS_cascade'};
n_seeds     = 3;
n_episodes  = 300;

%% ---- Train ----
results = struct();

for c = 1:length(controllers)
    ctrl_name = controllers{c};
    sim_local = sim;
    
    % Inner parameter ranges — bandwidth-matched (100-300 rad/s)
    switch ctrl_name
        case 'PD_cascade'
            sim_local.p1_range.mid  = (3+28)/2;         sim_local.p1_range.half = (28-3)/2;
            sim_local.p2_range.mid  = (0.025+0.21)/2;   sim_local.p2_range.half = (0.21-0.025)/2;
            sim_local.p1_rate = 4.0;
            sim_local.p2_rate = 0.013;
        case 'SDS_cascade'
            sim_local.p1_range.mid  = (100+300)/2;      sim_local.p1_range.half = (300-100)/2;
            sim_local.p2_range.mid  = (0.4+1.7)/2;      sim_local.p2_range.half = (1.7-0.4)/2;
            sim_local.p1_rate = 20;1
            sim_local.p2_rate = 0.1;
    end
    
    res = train_multiseed(plant, sim_local, ctrl_name, n_seeds, n_episodes);
    
    agent_seed1 = res.final_agents{1};
    env_eval = create_sea_env(plant, sim_local, ctrl_name);
    [~, traj_seed1] = evaluate_policy(agent_seed1, env_eval, plant, sim_local, 3);
    res.traj_seed1 = traj_seed1;
    res.sim_used = sim_local;
    
    results.(ctrl_name) = res;
end

%% ---- Sim-to-real ----
fprintf('\n==== Sim-to-real test (+20%% J_l) ====\n');
plant_perturbed = plant;
plant_perturbed.Jl = 1.2 * plant.Jl;

for c = 1:length(controllers)
    ctrl_name = controllers{c};
    fprintf('  %s...\n', ctrl_name);
    sim_local = results.(ctrl_name).sim_used;
    rewards_p = zeros(n_seeds, 1);
    NTEs_p    = zeros(n_seeds, 1);
    for s = 1:n_seeds
        env_p = create_sea_env(plant_perturbed, sim_local, ctrl_name);
        [m_p, ~] = evaluate_policy(results.(ctrl_name).final_agents{s}, ...
                                    env_p, plant_perturbed, sim_local, 5);
        rewards_p(s) = m_p.total_reward;
        NTEs_p(s)    = m_p.NTE;
    end
    results.(ctrl_name).perturbed.reward_mean = mean(rewards_p);
    results.(ctrl_name).perturbed.reward_std  = std(rewards_p);
    results.(ctrl_name).perturbed.NTE_mean    = mean(NTEs_p);
    results.(ctrl_name).perturbed.NTE_std     = std(NTEs_p);
end

%% ---- Plots ----
plot_learning_curves_multiseed(results, controllers);
plot_trajectories(results, controllers);
plot_parameter_evolution(results, controllers);
plot_metrics_bars_multiseed(results, controllers);
plot_sim2real_gap_multiseed(results, controllers);

%% ---- Save ----
save('rl_compare_fixed_outer.mat', 'results', 'controllers', 'plant', 'sim');

%% ---- Summary ----
fprintf('\n==== Summary ====\n');
fprintf('%-15s | Reward nom | Reward pert | NTE nom | NTE pert\n', 'Controller');
fprintf('%s\n', repmat('-', 1, 75));
for c = 1:length(controllers)
    name = controllers{c};
    m = results.(name).metrics_per_seed;
    rm = mean([m.total_reward]);  rs = std([m.total_reward]);
    nm = mean([m.NTE]);           ns = std([m.NTE]);
    pm = results.(name).perturbed.reward_mean;
    ps = results.(name).perturbed.reward_std;
    pnm = results.(name).perturbed.NTE_mean;
    pns = results.(name).perturbed.NTE_std;
    fprintf('%-15s | %7.2f±%5.2f | %7.2f±%5.2f | %.3f±%.3f | %.3f±%.3f\n', ...
            name, rm, rs, pm, ps, nm, ns, pnm, pns);
end
