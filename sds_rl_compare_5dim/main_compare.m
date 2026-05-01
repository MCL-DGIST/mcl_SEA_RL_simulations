% =========================================================================
% OVERNIGHT RUN — 5-dim action (4 gains + q_des delta) + disturbance
%
% Action: [Kp_out, Kd_out, p1, p2, q_des_delta]
%   q_des = q_target + q_des_delta   (relative reference shaping)
%
% Reward based on (q_target - q_l), NOT (q_des - q_l).
% Policy learns WHEN to deviate q_des from q_target to improve tracking.
%
% Training includes random load disturbances.
% Post-training: step + sine disturbance sweeps.
% =========================================================================

clear; clc; close all;

fprintf('===============================================\n');
fprintf('Overnight 5-dim run started: %s\n', datestr(now));
fprintf('===============================================\n\n');
t_start_total = tic;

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

sim.sine.f_fixed = 1.0;
sim.sine.A_fixed = 0.3;

sim.obs_scales   = [1.0; 20.0; 1.0; 20.0; 0.5; 2.0; 1.0];
sim.reward_scale = 10;

% Disturbance (training)
sim.dist.enable   = true;
sim.dist.max_amp  = 0.3;

%% ---- Outer PD ranges ----
omega_out_lo = 5;    omega_out_hi = 60;
zeta_out_lo  = 0.3;   zeta_out_hi  = 1.7;

Kp_out_lo = omega_out_lo^2 * plant.Jl;
Kp_out_hi = omega_out_hi^2 * plant.Jl;
Kd_out_lo = 2 * zeta_out_lo * omega_out_lo * plant.Jl;
Kd_out_hi = 2 * zeta_out_hi * omega_out_hi * plant.Jl;

sim.Kp_out_range.mid  = (Kp_out_lo + Kp_out_hi) / 2;
sim.Kp_out_range.half = (Kp_out_hi - Kp_out_lo) / 2;
sim.Kd_out_range.mid  = (Kd_out_lo + Kd_out_hi) / 2;
sim.Kd_out_range.half = (Kd_out_hi - Kd_out_lo) / 2;
sim.Kp_out_rate = 0.05;
sim.Kd_out_rate = 0.002;

%% ---- q_des delta (NEW, 5th parameter) ----
sim.q_des_delta_max  = 0.10;   % ± 0.10 rad max deviation from q_target
sim.q_des_delta_rate = 0.02;   % max change per policy step (20ms)
% → ≈ 1.0 rad/s (50 Hz * 0.02)

fprintf('Outer ranges: Kp [%.3f, %.3f], Kd [%.4f, %.4f]\n', Kp_out_lo, Kp_out_hi, Kd_out_lo, Kd_out_hi);
fprintf('q_des delta: +/- %.2f rad, rate %.3f\n', sim.q_des_delta_max, sim.q_des_delta_rate);
fprintf('Disturbance: enabled, max_amp=%.2f Nm\n', sim.dist.max_amp);

%% ===========================================================
%%  PART 1 — Training
%% ===========================================================
controllers = {'PD_cascade', 'SDS_cascade'};
n_seeds     = 3;
n_episodes  = 300;

results = struct();

for c = 1:length(controllers)
    ctrl_name = controllers{c};
    sim_local = sim;
    
    switch ctrl_name
        case 'PD_cascade'
            sim_local.p1_range.mid  = (1+50)/2;         sim_local.p1_range.half = (50-1)/2;
            sim_local.p2_range.mid  = (0.01+0.5)/2;   sim_local.p2_range.half = (0.5-0.01)/2;
            sim_local.p1_rate = 4.0;
            sim_local.p2_rate = 0.013;
        case 'SDS_cascade'
            sim_local.p1_range.mid  = (100+500)/2;      sim_local.p1_range.half = (500-100)/2;
            % Widened zeta range based on earlier finding
            sim_local.p2_range.mid  = (0.3+2.0)/2;      sim_local.p2_range.half = (2.0-0.3)/2;
            sim_local.p1_rate = 5;
            sim_local.p2_rate = 0.05;
    end
    
    t_s = tic;
    res = train_multiseed(plant, sim_local, ctrl_name, n_seeds, n_episodes);
    fprintf('  %s training: %.1f min\n', ctrl_name, toc(t_s)/60);
    
    agent_seed1 = res.final_agents{1};
    env_eval    = create_sea_env(plant, sim_local, ctrl_name);
    [m_seed1, traj_seed1] = evaluate_policy(agent_seed1, env_eval, plant, sim_local, 3);
    res.traj_seed1       = traj_seed1;
    res.metrics_per_type = m_seed1.per_type;
    res.sim_used         = sim_local;
    
    results.(ctrl_name) = res;
    save('overnight_5dim_intermediate.mat', 'results', 'controllers', 'plant', 'sim');
end

%% ---- Training plots ----
plot_learning_curves_multiseed(results, controllers);
plot_multiref_trajectories(results, controllers);
plot_multiref_parameters_4dim(results, controllers);   % Kp_out, Kd_out, p1, p2
plot_q_des_evolution(results, controllers);             % New: q_des vs q_target
plot_per_type_metrics(results, controllers);

%% ===========================================================
%%  PART 2 — Step disturbance scan
%% ===========================================================
fprintf('\n==== Part 2: Step disturbance scan ====\n');

dist_amps = [0, 0.1, 0.2, 0.3, 0.4];
dist_t_on = 1.5;
ref_types = {'sine', 'step', 'trapezoid'};

step_results = struct();
for c = 1:length(controllers)
    name = controllers{c};
    sim_c = results.(name).sim_used;
    agent = results.(name).final_agents{1};
    
    NTE_mat    = zeros(length(dist_amps), length(ref_types));
    recov_mat  = zeros(length(dist_amps), length(ref_types));
    
    for ia = 1:length(dist_amps)
        for ir = 1:length(ref_types)
            dist_cfg.type = 'step';
            dist_cfg.A    = dist_amps(ia);
            dist_cfg.t_on = dist_t_on;
            
            [nte_val, recov_val] = disturbance_rollout_eval( ...
                agent, plant, sim_c, name, ref_types{ir}, dist_cfg);
            
            NTE_mat(ia, ir)   = nte_val;
            recov_mat(ia, ir) = recov_val;
        end
    end
    
    step_results.(name).NTE_mat    = NTE_mat;
    step_results.(name).recov_mat  = recov_mat;
    step_results.(name).dist_amps  = dist_amps;
    step_results.(name).ref_types  = ref_types;
end

figure('Position', [100 100 1100 450]);
colors = {[0.8 0.2 0.2], [0.2 0.7 0.4]};
markers = {'o', 's'};
for ir = 1:length(ref_types)
    subplot(1, length(ref_types), ir);
    hold on;
    for c = 1:length(controllers)
        name = controllers{c};
        plot(dist_amps, step_results.(name).NTE_mat(:, ir), ...
             ['-', markers{c}], 'LineWidth', 1.8, 'Color', colors{c}, ...
             'MarkerSize', 8, 'DisplayName', strrep(name, '_', ' '));
    end
    xlabel('Step disturbance [Nm]'); ylabel('NTE');
    title(sprintf('Reference: %s', ref_types{ir}));
    legend('Location', 'best'); grid on;
end
sgtitle('Step disturbance rejection', 'FontSize', 13);
saveas(gcf, 'fig_step_disturbance_scan.png');

%% ===========================================================
%%  PART 3 — Sine disturbance frequency sweep
%% ===========================================================
fprintf('\n==== Part 3: Sine disturbance frequency sweep ====\n');

dist_freqs    = [0.5, 1.0, 2.0, 4.0, 8.0];
dist_amp_sine = 0.2;
ref_test_sine = 'sine';

sine_results = struct();
for c = 1:length(controllers)
    name = controllers{c};
    sim_c = results.(name).sim_used;
    agent = results.(name).final_agents{1};
    
    NTE_vs_freq = zeros(length(dist_freqs), 1);
    for iif = 1:length(dist_freqs)
        dist_cfg.type = 'sine';
        dist_cfg.A    = dist_amp_sine;
        dist_cfg.f    = dist_freqs(iif);
        dist_cfg.t_on = 0.5;
        
        [nte_val, ~] = disturbance_rollout_eval( ...
            agent, plant, sim_c, name, ref_test_sine, dist_cfg);
        NTE_vs_freq(iif) = nte_val;
    end
    
    sine_results.(name).NTE_vs_freq = NTE_vs_freq;
    sine_results.(name).dist_freqs  = dist_freqs;
end

figure('Position', [100 100 700 400]);
hold on;
for c = 1:length(controllers)
    name = controllers{c};
    plot(dist_freqs, sine_results.(name).NTE_vs_freq, ...
         ['-', markers{c}], 'LineWidth', 1.8, 'Color', colors{c}, ...
         'MarkerSize', 8, 'DisplayName', strrep(name, '_', ' '));
end
set(gca, 'XScale', 'log');
xlabel('Disturbance frequency [Hz]');
ylabel('NTE');
title(sprintf('Sine disturbance (A=%.2f Nm) on sine tracking', dist_amp_sine));
legend('Location', 'best'); grid on;
saveas(gcf, 'fig_sine_disturbance_sweep.png');

%% ===========================================================
%%  SAVE
%% ===========================================================
save('overnight_5dim_full.mat', ...
     'results', 'step_results', 'sine_results', ...
     'controllers', 'plant', 'sim');

%% ===========================================================
%%  SUMMARY
%% ===========================================================
fprintf('\n===============================================\n');
fprintf('Completed: %s  (%.1f min total)\n', datestr(now), toc(t_start_total)/60);
fprintf('===============================================\n\n');

fprintf('==== Nominal Summary ====\n');
fprintf('%-15s | Reward | NTE\n', 'Controller');
fprintf('%s\n', repmat('-', 1, 45));
for c = 1:length(controllers)
    name = controllers{c};
    m = results.(name).metrics_per_seed;
    rm = mean([m.total_reward]);  rs = std([m.total_reward]);
    nm = mean([m.NTE]);           ns = std([m.NTE]);
    fprintf('%-15s | %6.3f±%5.3f | %.3f±%.3f\n', name, rm, rs, nm, ns);
end

fprintf('\n==== Step disturbance NTE @ 0.3 Nm, t=1.5s ====\n');
fprintf('%-15s | sine  | step  | trapez\n', 'Controller');
fprintf('%s\n', repmat('-', 1, 50));
for c = 1:length(controllers)
    name = controllers{c};
    idx_03 = find(abs(dist_amps - 0.3) < 1e-6);
    nte_row = step_results.(name).NTE_mat(idx_03, :);
    fprintf('%-15s | %.3f | %.3f | %.3f\n', name, nte_row(1), nte_row(2), nte_row(3));
end

fprintf('\n==== Sine disturbance @ 2 Hz, 0.2 Nm ====\n');
for c = 1:length(controllers)
    name = controllers{c};
    idx_2 = find(abs(dist_freqs - 2.0) < 1e-6);
    fprintf('  %-15s: %.3f\n', name, sine_results.(name).NTE_vs_freq(idx_2));
end
