% =========================================================================
% Test trained 4-dim-action policy on different reference types.
%
% Loads agents from rl_compare_4dim.mat, rolls them out on a user-selected
% reference, compares PD and SDS cascade.
%
% Reference types: sine, multi_sine, chirp, step, trapezoid, custom
% Edit CONFIG below, then run.
% =========================================================================

% clear; clc; close all;

%% ==================== CONFIG ====================
ref_type  = 'chirp';
T_episode = 300.0;
seed_idx  = 1;
% mat_file  = 'rl_compare_4dim.mat';

ref_params = struct();
switch ref_type
    case 'sine'
        ref_params.A = 0.3;  ref_params.f = 1.0;  ref_params.phi = 0;
    case 'multi_sine'
        ref_params.A1 = 0.2;  ref_params.f1 = 1.0;
        ref_params.A2 = 0.1;  ref_params.f2 = 3.0;
    case 'chirp'
        ref_params.A  = 0.3;  ref_params.f0 = 0.5;  ref_params.f1 = 40.0;
    case 'step'
        ref_params.A      = 0.3;   ref_params.t_step = 0.5;
    case 'trapezoid'
        ref_params.A      = 0.3;
        ref_params.t_up   = 0.3;
        ref_params.t_hold = 2.0;
        ref_params.t_down = 0.3;
    case 'custom'
        ref_params.fun = @(t) deal(0.3*sin(2*pi*1.0*t), 0.3*2*pi*1.0*cos(2*pi*1.0*t));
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
    fprintf('%-15s |  %.4f  |  %.4f   |  %.4f\n', ...
        name, rms(err), max(abs(err)), rms(r.u_ref_applied));
end

%% ==================== PLOTS ====================
figure('Position', [100 100 1200 700]);
colors = {[0.8 0.2 0.2], [0.2 0.7 0.4]};

% Tracking
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    subplot(3, 2, c); hold on;
    plot(r.t, r.q_target, 'k--', 'LineWidth', 1.4, 'DisplayName', 'q_{target}');
    plot(r.t, r.q_l,      'LineWidth', 1.8, 'Color', colors{c}, 'DisplayName', 'q_l');
    ylabel('Position [rad]');
    title(sprintf('%s — Tracking', strrep(name, '_', ' ')));
    legend('Location', 'best'); grid on;
end

% Error
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    subplot(3, 2, 2+c);
    plot(r.t, r.q_target - r.q_l, 'LineWidth', 1.2, 'Color', colors{c});
    ylabel('Error [rad]');
    title(sprintf('%s — Tracking error', strrep(name, '_', ' ')));
    grid on;
end

% u_ref (outer command)
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    subplot(3, 2, 4+c);
    plot(r.t, r.u_ref_applied, 'LineWidth', 1.2, 'Color', colors{c});
    ylabel('u_{ref} [Nm]');  xlabel('Time [s]');
    title(sprintf('%s — Outer PD command', strrep(name, '_', ' ')));
    grid on;
end

sgtitle(sprintf('Policy Test on Reference: %s', ref_type), 'FontSize', 13);
saveas(gcf, sprintf('fig_test_%s.png', ref_type));

% Parameter evolution (4 params per controller in one figure each)
for c = 1:length(controllers)
    name = controllers{c};
    r = rollouts.(name);
    if strcmp(name, 'PD_cascade')
        lbl_in = {'K_p^{inner}', 'K_d^{inner}'};
    else
        lbl_in = {'\omega_n', '\zeta'};
    end
    
    figure('Position', [100 100 1100 700]);
    subplot(4,1,1); plot(r.t, r.Kp_out_applied, 'LineWidth', 1.3, 'Color', colors{c});
    ylabel('K_p^{out}'); title(sprintf('%s — Outer Kp', strrep(name, '_', ' '))); grid on;
    
    subplot(4,1,2); plot(r.t, r.Kd_out_applied, 'LineWidth', 1.3, 'Color', colors{c});
    ylabel('K_d^{out}'); title('Outer Kd'); grid on;
    
    subplot(4,1,3); plot(r.t, r.p1_applied, 'LineWidth', 1.3, 'Color', colors{c});
    ylabel(lbl_in{1}); title(sprintf('Inner %s', lbl_in{1})); grid on;
    
    subplot(4,1,4); plot(r.t, r.p2_applied, 'LineWidth', 1.3, 'Color', colors{c});
    ylabel(lbl_in{2}); xlabel('Time [s]'); title(sprintf('Inner %s', lbl_in{2})); grid on;
    
    sgtitle(sprintf('%s — 4 parameters on %s', strrep(name, '_', ' '), ref_type), 'FontSize', 13);
    saveas(gcf, sprintf('fig_test_params_%s_%s.png', name, ref_type));
end

save(sprintf('test_%s_results.mat', ref_type), 'rollouts', 'ref_type', 'ref_params');
fprintf('\nDone. Results saved.\n');

% =========================================================================
function r = do_rollout(agent, sim, plant, ctrl_name, ref_type, ref_params, T_episode)
% Manual rollout with custom reference, 4-dim action.

    dt          = sim.dt;
    policy_rate = sim.policy_rate;
    n_policy_steps = round(T_episode * policy_rate);
    n_inner = round(1 / policy_rate / dt);
    
    x = zeros(4, 1);
    t = 0;
    ctrl_state = [];
    ctrl_params.Kp_out = sim.Kp_out_range.mid;
    ctrl_params.Kd_out = sim.Kd_out_range.mid;
    ctrl_params.p1     = sim.p1_range.mid;
    ctrl_params.p2     = sim.p2_range.mid;
    
    t_log   = zeros(n_policy_steps, 1);
    qt_log  = zeros(n_policy_steps, 1);
    qdt_log = zeros(n_policy_steps, 1);
    ql_log  = zeros(n_policy_steps, 1);
    qm_log  = zeros(n_policy_steps, 1);
    uref_log = zeros(n_policy_steps, 1);
    Kp_out_log = zeros(n_policy_steps, 1);
    Kd_out_log = zeros(n_policy_steps, 1);
    p1_log  = zeros(n_policy_steps, 1);
    p2_log  = zeros(n_policy_steps, 1);
    
    for k = 1:n_policy_steps
        [q_target, qdot_target] = reference_gen(t, ref_type, ref_params, T_episode);
        
        e_q = q_target - x(3);
        obs_raw = [x(:); q_target; qdot_target; e_q];
        obs = double(obs_raw ./ sim.obs_scales(:));
        
        action_raw = getAction(agent, obs);
        if iscell(action_raw); action_raw = action_raw{1}; end
        action = action_raw(:);
        
        Kp_out_tgt = sim.Kp_out_range.mid + action(1) * sim.Kp_out_range.half;
        Kd_out_tgt = sim.Kd_out_range.mid + action(2) * sim.Kd_out_range.half;
        p1_tgt     = sim.p1_range.mid     + action(3) * sim.p1_range.half;
        p2_tgt     = sim.p2_range.mid     + action(4) * sim.p2_range.half;
        
        ctrl_params.Kp_out = rate_limit(ctrl_params.Kp_out, Kp_out_tgt, sim.Kp_out_rate, sim.Kp_out_range);
        ctrl_params.Kd_out = rate_limit(ctrl_params.Kd_out, Kd_out_tgt, sim.Kd_out_rate, sim.Kd_out_range);
        ctrl_params.p1     = rate_limit(ctrl_params.p1,     p1_tgt,     sim.p1_rate,     sim.p1_range);
        ctrl_params.p2     = rate_limit(ctrl_params.p2,     p2_tgt,     sim.p2_rate,     sim.p2_range);
        
        params.Kp_outer = ctrl_params.Kp_out;
        params.Kd_outer = ctrl_params.Kd_out;
        switch ctrl_name
            case 'PD_cascade'
                params.Kp_inner = ctrl_params.p1;
                params.Kd_inner = ctrl_params.p2;
            case 'SDS_cascade'
                params.wn       = ctrl_params.p1;
                params.zeta     = ctrl_params.p2;
        end
        
        u_ref_cmd = params.Kp_outer * (q_target - x(3)) + params.Kd_outer * (qdot_target - x(4));
        u_ref_cmd = max(-5, min(5, u_ref_cmd));
        
        t_log(k)   = t;
        qt_log(k)  = q_target;
        qdt_log(k) = qdot_target;
        ql_log(k)  = x(3);
        qm_log(k)  = x(1);
        uref_log(k)   = u_ref_cmd;
        Kp_out_log(k) = ctrl_params.Kp_out;
        Kd_out_log(k) = ctrl_params.Kd_out;
        p1_log(k)  = ctrl_params.p1;
        p2_log(k)  = ctrl_params.p2;
        
        for m = 1:n_inner
            [q_tk, qd_tk] = reference_gen(t, ref_type, ref_params, T_episode);
            [tau_m, ctrl_state] = lowlevel_ctrl(x, q_tk, qd_tk, plant, ctrl_name, ...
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
    
    r.t             = t_log;
    r.q_target      = qt_log;
    r.qdot_target   = qdt_log;
    r.q_l           = ql_log;
    r.q_m           = qm_log;
    r.u_ref_applied = uref_log;
    r.Kp_out_applied = Kp_out_log;
    r.Kd_out_applied = Kd_out_log;
    r.p1_applied    = p1_log;
    r.p2_applied    = p2_log;
end

% =========================================================================
function [q, qdot] = reference_gen(t, ref_type, p, T_nom)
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
            f_inst = p.f0 + (p.f1 - p.f0) * (t / T_nom);
            phase  = 2*pi * (p.f0 * t + (p.f1 - p.f0) * t^2 / (2 * T_nom));
            q      = p.A * sin(phase);
            qdot   = p.A * 2*pi * f_inst * cos(phase);
        case 'step'
            q    = p.A * (t >= p.t_step);
            qdot = 0;
        case 'trapezoid'
            if t < p.t_up
                q    = p.A * (t / p.t_up);
                qdot = p.A / p.t_up;
            elseif t < p.t_up + p.t_hold
                q    = p.A;
                qdot = 0;
            elseif t < p.t_up + p.t_hold + p.t_down
                tl = t - (p.t_up + p.t_hold);
                q    = p.A * (1 - tl / p.t_down);
                qdot = -p.A / p.t_down;
            else
                q = 0;  qdot = 0;
            end
        case 'custom'
            [q, qdot] = p.fun(t);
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
