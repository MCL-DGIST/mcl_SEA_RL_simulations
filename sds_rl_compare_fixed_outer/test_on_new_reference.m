% =========================================================================
% Test trained policy on different reference types
%
% Loads agents from rl_compare_uref.mat and evaluates them on references
% different from training. Compares PD and SDS cascade policies.
%
% Reference types:
%   1. 'sine'         — sine at specified freq/amp (baseline)
%   2. 'multi_sine'   — sum of two sines
%   3. 'chirp'        — frequency sweep
%   4. 'step'         — step to specified amplitude
%   5. 'trapezoid'    — up-hold-down profile
%   6. 'custom'       — user-defined via anonymous function
%
% Usage: edit CONFIG section below, then run.
% =========================================================================

% clear; clc; close all;

%% ==================== CONFIG ====================
ref_type  = 'chirp';       % choose: 'sine', 'multi_sine', 'chirp', 'step', 'trapezoid', 'custom'
T_episode = 3.0;           % seconds
seed_idx  = 1;             % which seed's agent to use
mat_file  = 'rl_compare_uref.mat';

% Reference-specific parameters
ref_params = struct();
switch ref_type
    case 'sine'
        ref_params.A = 0.3;       % rad
        ref_params.f = 8.0;       % Hz (try off-training freq)
        ref_params.phi = 0;
    case 'multi_sine'
        ref_params.A1 = 0.2;  ref_params.f1 = 6.0;
        ref_params.A2 = 0.1;  ref_params.f2 = 12.0;
    case 'chirp'
        ref_params.A     = 0.3;       % rad
        ref_params.f0    = 2.0;       % start Hz
        ref_params.f1    = 15.0;      % end Hz
    case 'step'
        ref_params.A      = 0.3;       % step amplitude rad
        ref_params.t_step = 0.5;       % step time
    case 'trapezoid'
        ref_params.A      = 0.3;       % rad
        ref_params.t_up   = 0.3;       % ramp-up duration
        ref_params.t_hold = 1.5;       % hold duration
        ref_params.t_down = 0.3;       % ramp-down duration
    case 'custom'
        % User-defined anonymous function: t → [q_target, qdot_target]
        ref_params.fun = @(t) deal(0.3*sin(2*pi*5*t) + 0.1*sin(2*pi*15*t), ...
                                    0.3*2*pi*5*cos(2*pi*5*t) + 0.1*2*pi*15*cos(2*pi*15*t));
end

%% ==================== LOAD AGENTS ====================
if ~exist('results', 'var')
    load(mat_file);
    fprintf('Loaded from %s\n', mat_file);
end

controllers = {'PD_cascade', 'SDS_cascade'};
agents = struct();
sims   = struct();
for c = 1:length(controllers)
    name = controllers{c};
    agents.(name) = results.(name).final_agents{seed_idx};
    sims.(name)   = results.(name).sim_used;
    if isprop(agents.(name), 'UseExplorationPolicy')
        agents.(name).UseExplorationPolicy = false;
    end
end

fprintf('\n==== Testing on reference type: %s ====\n', ref_type);

%% ==================== ROLLOUT ====================
rollouts = struct();
for c = 1:length(controllers)
    name = controllers{c};
    fprintf('  Rolling out %s...\n', name);
    rollouts.(name) = do_rollout(agents.(name), sims.(name), plant, ...
                                  name, ref_type, ref_params, T_episode);
end

%% ==================== METRICS ====================
fprintf('\n==== Metrics ====\n');
fprintf('%-15s | RMS error | Peak error | RMS u_ref\n', 'Controller');
fprintf('%s\n', repmat('-', 1, 55));
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    err = r.q_target - r.q_l;
    fprintf('%-15s |  %.4f  |  %.4f  |  %.4f\n', ...
        name, rms(err), max(abs(err)), rms(r.u_ref_applied));
end

%% ==================== PLOT ====================
figure('Position', [100 100 1200 700]);
colors = {[0.8 0.2 0.2], [0.2 0.7 0.4]};

% Row 1: Tracking
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    
    subplot(3, 2, c);
    hold on;
    plot(r.t, r.q_target, 'k--', 'LineWidth', 1.4, 'DisplayName', 'q_{target}');
    plot(r.t, r.q_l,      'LineWidth', 1.8, 'Color', colors{c}, 'DisplayName', 'q_l (load)');
    ylabel('Position [rad]');
    title(sprintf('%s — Tracking', strrep(name, '_', ' ')));
    legend('Location', 'best');
    grid on;
end

% Row 2: Tracking error
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    
    subplot(3, 2, 2+c);
    plot(r.t, r.q_target - r.q_l, 'LineWidth', 1.2, 'Color', colors{c});
    ylabel('Error [rad]');
    title(sprintf('%s — Tracking error', strrep(name, '_', ' ')));
    grid on;
end

% Row 3: u_ref
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    
    subplot(3, 2, 4+c);
    plot(r.t, r.u_ref_applied, 'LineWidth', 1.2, 'Color', colors{c});
    ylabel('u_{ref} [Nm]');
    xlabel('Time [s]');
    title(sprintf('%s — Policy command', strrep(name, '_', ' ')));
    grid on;
end

sgtitle(sprintf('Policy Test on Reference Type: %s', ref_type), 'FontSize', 13);
saveas(gcf, sprintf('fig_test_%s.png', ref_type));

% Parameter evolution plot (separate figure)
figure('Position', [100 100 1200 500]);
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    
    subplot(2, 2, c);
    plot(r.t, r.p1_applied, 'LineWidth', 1.4, 'Color', colors{c});
    ylabel(ifthen(strcmp(name, 'PD_cascade'), 'K_p^{inner}', '\omega_n'));
    title(sprintf('%s — p1', strrep(name, '_', ' ')));
    grid on;
    
    subplot(2, 2, 2+c);
    plot(r.t, r.p2_applied, 'LineWidth', 1.4, 'Color', colors{c});
    ylabel(ifthen(strcmp(name, 'PD_cascade'), 'K_d^{inner}', '\zeta'));
    xlabel('Time [s]');
    title(sprintf('%s — p2', strrep(name, '_', ' ')));
    grid on;
end
sgtitle(sprintf('Parameter response on %s reference', ref_type), 'FontSize', 13);
saveas(gcf, sprintf('fig_test_params_%s.png', ref_type));

save(sprintf('test_%s_results.mat', ref_type), 'rollouts', 'ref_type', 'ref_params');
fprintf('\nDone. Results saved.\n');

% =========================================================================
function r = do_rollout(agent, sim, plant, ctrl_name, ref_type, ref_params, T_episode)
% Manual rollout with custom reference.
% Mirrors sea_step logic but uses custom reference generator.

    dt         = sim.dt;
    policy_rate = sim.policy_rate;
    n_policy_steps = round(T_episode * policy_rate);
    n_inner = round(1 / policy_rate / dt);
    
    % State
    x = zeros(4, 1);
    t = 0;
    ctrl_state = [];
    ctrl_params.p1 = sim.p1_range.mid;
    ctrl_params.p2 = sim.p2_range.mid;
    u_ref_prev = 0;
    
    % Logs
    t_log = zeros(n_policy_steps, 1);
    qt_log = zeros(n_policy_steps, 1);
    qdt_log = zeros(n_policy_steps, 1);
    ql_log = zeros(n_policy_steps, 1);
    qm_log = zeros(n_policy_steps, 1);
    uref_raw_log = zeros(n_policy_steps, 1);
    uref_app_log = zeros(n_policy_steps, 1);
    p1_target_log = zeros(n_policy_steps, 1);
    p1_applied_log = zeros(n_policy_steps, 1);
    p2_target_log = zeros(n_policy_steps, 1);
    p2_applied_log = zeros(n_policy_steps, 1);
    
    for k = 1:n_policy_steps
        % Reference at current time
        [q_target, qdot_target] = reference_gen(t, ref_type, ref_params);
        
        % Observation (normalized)
        e_q = q_target - x(3);
        obs_raw = [x(:); q_target; qdot_target; e_q];
        obs = double(obs_raw ./ sim.obs_scales(:));
        
        % Get action
        action_raw = getAction(agent, obs);
        if iscell(action_raw); action_raw = action_raw{1}; end
        action = action_raw(:);
        
        % Parse action
        u_ref_cmd = action(1) * sim.u_ref_max;
        p1_tgt = sim.p1_range.mid + action(2) * sim.p1_range.half;
        p2_tgt = sim.p2_range.mid + action(3) * sim.p2_range.half;
        
        % Rate limit u_ref
        delta_u = max(-sim.u_ref_rate, min(sim.u_ref_rate, u_ref_cmd - u_ref_prev));
        u_ref = u_ref_prev + delta_u;
        u_ref_prev = u_ref;
        
        % Rate limit params
        ctrl_params.p1 = rate_limit(ctrl_params.p1, p1_tgt, sim.p1_rate, sim.p1_range);
        ctrl_params.p2 = rate_limit(ctrl_params.p2, p2_tgt, sim.p2_rate, sim.p2_range);
        
        % Map to controller-specific names
        switch ctrl_name
            case 'PD_cascade'
                params.Kp_inner = ctrl_params.p1;
                params.Kd_inner = ctrl_params.p2;
            case 'SDS_cascade'
                params.wn       = ctrl_params.p1;
                params.zeta     = ctrl_params.p2;
        end
        
        % Log
        t_log(k) = t;
        qt_log(k) = q_target;
        qdt_log(k) = qdot_target;
        ql_log(k) = x(3);
        qm_log(k) = x(1);
        uref_raw_log(k) = u_ref_cmd;
        uref_app_log(k) = u_ref;
        p1_target_log(k) = p1_tgt;
        p1_applied_log(k) = ctrl_params.p1;
        p2_target_log(k) = p2_tgt;
        p2_applied_log(k) = ctrl_params.p2;
        
        % Inner loop
        for m = 1:n_inner
            [tau_m, ctrl_state] = lowlevel_ctrl(x, u_ref, plant, ctrl_name, ...
                                                 ctrl_state, dt, params);
            xdot = sea_dynamics(x, tau_m, plant);
            x = x + xdot * dt;
            t = t + dt;
            
            if any(abs(x) > 20) || any(isnan(x))
                x = zeros(4, 1);
                ctrl_state = [];
            end
        end
    end
    
    r.t = t_log;
    r.q_target = qt_log;
    r.qdot_target = qdt_log;
    r.q_l = ql_log;
    r.q_m = qm_log;
    r.u_ref_raw = uref_raw_log;
    r.u_ref_applied = uref_app_log;
    r.p1_target = p1_target_log;
    r.p1_applied = p1_applied_log;
    r.p2_target = p2_target_log;
    r.p2_applied = p2_applied_log;
end

% =========================================================================
function [q, qdot] = reference_gen(t, ref_type, p)
% Generate q_target(t) and its derivative qdot_target(t).

    switch ref_type
        case 'sine'
            w = 2*pi*p.f;
            q    = p.A * sin(w*t + p.phi);
            qdot = p.A * w * cos(w*t + p.phi);
            
        case 'multi_sine'
            w1 = 2*pi*p.f1;  w2 = 2*pi*p.f2;
            q    = p.A1*sin(w1*t) + p.A2*sin(w2*t);
            qdot = p.A1*w1*cos(w1*t) + p.A2*w2*cos(w2*t);
            
        case 'chirp'
            % Linear frequency sweep f0 → f1 over total episode
            % Instantaneous freq: f(t) = f0 + (f1-f0) * t / T, integrated phase
            % For display, use chirp with reasonable chirp rate.
            T_nom = 3.0;  % assumed episode length; scales phase progression
            f_inst = p.f0 + (p.f1 - p.f0) * (t / T_nom);
            phase  = 2*pi * (p.f0 * t + (p.f1 - p.f0) * t^2 / (2 * T_nom));
            q      = p.A * sin(phase);
            % derivative: A * cos(phase) * dphase/dt ; dphase/dt = 2*pi*f_inst
            qdot   = p.A * 2*pi * f_inst * cos(phase);
            
        case 'step'
            q    = p.A * (t >= p.t_step);
            qdot = 0;  % (impulsive at step; smoothing if needed, but zero average)
            
        case 'trapezoid'
            if t < p.t_up
                q    = p.A * (t / p.t_up);
                qdot = p.A / p.t_up;
            elseif t < p.t_up + p.t_hold
                q    = p.A;
                qdot = 0;
            elseif t < p.t_up + p.t_hold + p.t_down
                t_local = t - (p.t_up + p.t_hold);
                q    = p.A * (1 - t_local / p.t_down);
                qdot = -p.A / p.t_down;
            else
                q = 0;  qdot = 0;
            end
            
        case 'custom'
            [q, qdot] = p.fun(t);
            
        otherwise
            error('Unknown reference type: %s', ref_type);
    end
end

% =========================================================================
function val_new = rate_limit(val_old, val_target, max_rate, range_struct)
    delta = val_target - val_old;
    delta = max(-max_rate, min(max_rate, delta));
    val_new = val_old + delta;
    val_new = max(range_struct.mid - range_struct.half, ...
                  min(range_struct.mid + range_struct.half, val_new));
end

% =========================================================================
function y = ifthen(cond, a, b)
    if cond, y = a; else, y = b; end
end
