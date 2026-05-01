% =========================================================================
% Quick payload sweep test
%
% Takes already-trained agents from 'results' struct (in workspace or
% loaded from .mat), runs evaluation at multiple J_l values, records
% tracking performance and mean (wn, zeta) — checks if a mapping exists.
%
% Run AFTER main_compare has been executed and 'results' is in workspace.
% =========================================================================

clear; clc;

%% Load results if not in workspace
if ~exist('results', 'var')
    load('rl_compare_uref.mat');   % adjust filename if different
    fprintf('Loaded results from rl_compare_uref.mat\n');
end

%% Define payload sweep
Jl_nom = plant.Jl;
Jl_factors = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 1.7, 2.0];
n_payloads = length(Jl_factors);

controllers = {'PD_cascade', 'SDS_cascade'};
n_ctrl = length(controllers);

%% Sweep: for each payload, evaluate seed-1 policy
sweep_results = struct();

fprintf('\n==== Payload sweep test ====\n');
for c = 1:n_ctrl
    name = controllers{c};
    fprintf('\n-- %s --\n', name);
    
    agent   = results.(name).final_agents{1};    % seed 1
    sim_use = results.(name).sim_used;
    
    % Pre-allocate
    sweep_results.(name).Jl_factor = Jl_factors;
    sweep_results.(name).reward    = zeros(n_payloads, 1);
    sweep_results.(name).NTE       = zeros(n_payloads, 1);
    sweep_results.(name).p1_mean   = zeros(n_payloads, 1);   % Kp_inner or wn
    sweep_results.(name).p2_mean   = zeros(n_payloads, 1);   % Kd_inner or zeta
    sweep_results.(name).u_ref_mean    = zeros(n_payloads, 1);
    sweep_results.(name).u_ref_rms     = zeros(n_payloads, 1);
    
    for p = 1:n_payloads
        plant_p = plant;
        plant_p.Jl = Jl_factors(p) * Jl_nom;
        
        % Run 5 evaluation episodes, average
        env_p = create_sea_env(plant_p, sim_use, name);
        [m, trajs] = evaluate_policy(agent, env_p, plant_p, sim_use, 5);
        
        % Collect trajectory-level stats
        p1_all = [];  p2_all = [];  u_ref_all = [];
        for ep = 1:length(trajs)
            p1_all    = [p1_all;    trajs{ep}.p1_applied];
            p2_all    = [p2_all;    trajs{ep}.p2_applied];
            u_ref_all = [u_ref_all; trajs{ep}.u_ref_applied];
        end
        
        sweep_results.(name).reward(p)     = m.total_reward;
        sweep_results.(name).NTE(p)        = m.NTE;
        sweep_results.(name).p1_mean(p)    = mean(p1_all);
        sweep_results.(name).p2_mean(p)    = mean(p2_all);
        sweep_results.(name).u_ref_mean(p) = mean(u_ref_all);
        sweep_results.(name).u_ref_rms(p)  = rms(u_ref_all);
        
        fprintf('  Jl=%.2f×nom | reward=%7.3f | NTE=%.3f | p1=%7.2f | p2=%.3f\n', ...
                Jl_factors(p), m.total_reward, m.NTE, ...
                mean(p1_all), mean(p2_all));
    end
end

%% Plot results
figure('Position', [100 100 1200 700]);

% Row 1: tracking quality
subplot(2, 3, 1); hold on;
for c = 1:n_ctrl
    name = controllers{c};
    plot(Jl_factors, sweep_results.(name).reward, '-o', 'LineWidth', 1.8, ...
         'DisplayName', strrep(name, '_', ' '));
end
xlabel('J_l / J_l^{nom}'); ylabel('Evaluation reward');
title('Tracking quality vs payload');
legend('Location', 'best'); grid on;

subplot(2, 3, 2); hold on;
for c = 1:n_ctrl
    name = controllers{c};
    plot(Jl_factors, sweep_results.(name).NTE, '-o', 'LineWidth', 1.8, ...
         'DisplayName', strrep(name, '_', ' '));
end
xlabel('J_l / J_l^{nom}'); ylabel('NTE');
title('Normalized tracking error vs payload');
legend('Location', 'best'); grid on;

subplot(2, 3, 3); hold on;
for c = 1:n_ctrl
    name = controllers{c};
    plot(Jl_factors, sweep_results.(name).u_ref_rms, '-o', 'LineWidth', 1.8, ...
         'DisplayName', strrep(name, '_', ' '));
end
xlabel('J_l / J_l^{nom}'); ylabel('RMS(u_{ref}) [Nm]');
title('Policy effort vs payload');
legend('Location', 'best'); grid on;

% Row 2: parameter response
subplot(2, 3, 4);
plot(Jl_factors, sweep_results.PD_cascade.p1_mean, '-o', 'LineWidth', 1.8, ...
     'Color', [0.8 0.2 0.2]);
xlabel('J_l / J_l^{nom}'); ylabel('mean K_p^{inner}');
title('PD: K_p^{inner} vs payload'); grid on;

subplot(2, 3, 5);
plot(Jl_factors, sweep_results.SDS_cascade.p1_mean, '-o', 'LineWidth', 1.8, ...
     'Color', [0.2 0.7 0.4]);
xlabel('J_l / J_l^{nom}'); ylabel('mean \omega_n [rad/s]');
title('SDS: \omega_n vs payload'); grid on;

subplot(2, 3, 6);
plot(Jl_factors, sweep_results.SDS_cascade.p2_mean, '-o', 'LineWidth', 1.8, ...
     'Color', [0.2 0.7 0.4]);
xlabel('J_l / J_l^{nom}'); ylabel('mean \zeta');
title('SDS: \zeta vs payload'); grid on;

sgtitle('Payload sweep — trained policy response', 'FontSize', 13);
saveas(gcf, 'fig_payload_sweep.png');

%% Key analysis — is there a monotonic relationship?
fprintf('\n==== Monotonicity check ====\n');
fprintf('(Spearman rank correlation between payload and parameter mean)\n\n');
for c = 1:n_ctrl
    name = controllers{c};
    r_p1 = corr(Jl_factors', sweep_results.(name).p1_mean, 'Type', 'Spearman');
    r_p2 = corr(Jl_factors', sweep_results.(name).p2_mean, 'Type', 'Spearman');
    fprintf('  %s:\n', name);
    fprintf('    p1 ↔ J_l rank-corr: %+.3f\n', r_p1);
    fprintf('    p2 ↔ J_l rank-corr: %+.3f\n', r_p2);
end

%% Save
save('payload_sweep_results.mat', 'sweep_results', 'Jl_factors', 'Jl_nom');
fprintf('\nSaved to payload_sweep_results.mat\n');
