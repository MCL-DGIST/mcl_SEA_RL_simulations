function [metrics, traj] = evaluate_policy(agent, env, plant, sim, n_episodes_per_type)
% Run policy on each ref type separately (5-dim action).

    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    
    NTE_all    = zeros(n_types, n_episodes_per_type);
    reward_all = zeros(n_types, n_episodes_per_type);
    traj       = cell(n_types, n_episodes_per_type);
    
    for tt = 1:n_types
        for ep = 1:n_episodes_per_type
            data = run_one_episode(agent, plant, sim, ref_types{tt});
            data.ref_type = ref_types{tt};
            
            q_range = 2 * max(abs(data.q_target_series));
            if q_range < 1e-6, q_range = 0.3; end
            NTE_step = abs(data.q_target_series - data.q_l) / q_range;
            
            NTE_all(tt, ep)    = mean(NTE_step);
            reward_all(tt, ep) = sum(data.rewards);
            traj{tt, ep}       = data;
        end
    end
    
    metrics.NTE              = mean(NTE_all(:));
    metrics.NTE_std          = std(NTE_all(:));
    metrics.total_reward     = mean(reward_all(:));
    metrics.total_reward_std = std(reward_all(:));
    metrics.ECV              = 0;
    metrics.ECV_std          = 0;
    
    metrics.per_type = struct();
    for tt = 1:n_types
        metrics.per_type.(ref_types{tt}).NTE_mean    = mean(NTE_all(tt, :));
        metrics.per_type.(ref_types{tt}).NTE_std     = std(NTE_all(tt, :));
        metrics.per_type.(ref_types{tt}).reward_mean = mean(reward_all(tt, :));
        metrics.per_type.(ref_types{tt}).reward_std  = std(reward_all(tt, :));
    end
end

% -------------------------------------------------------------------------
function data = run_one_episode(agent, plant, sim, ref_type)
    if isprop(agent, 'UseExplorationPolicy')
        agent.UseExplorationPolicy = false;
    end
    
    ctrl_name = get_ctrl_name_from_agent_actions(agent, sim);
    
    ref.type = ref_type;
    switch ref_type
        case 'sine'
            ref.A   = sim.sine.A_fixed;
            ref.f   = sim.sine.f_fixed;
            ref.phi = 2 * pi * rand();
        case 'step'
            sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
            ref.A       = sgn * (0.15 + 0.15 * rand());
            ref.t_step  = 0.5;
        case 'trapezoid'
            sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
            ref.A       = sgn * (0.15 + 0.15 * rand());
            ref.t_up    = 0.3;
            ref.t_hold  = 2.0;
            ref.t_down  = 0.3;
    end
    
    x = zeros(4, 1);
    t = 0;
    ctrl_state = [];
    ctrl_params.Kp_out = sim.Kp_out_range.mid;
    ctrl_params.Kd_out = sim.Kd_out_range.mid;
    ctrl_params.p1     = sim.p1_range.mid;
    ctrl_params.p2     = sim.p2_range.mid;
    ctrl_params.q_des_delta = 0;
    
    dt_policy = 1 / sim.policy_rate;
    n_policy_steps = round(sim.ep_time * sim.policy_rate);
    n_inner = round(1 / sim.policy_rate / sim.dt);
    
    t_log = zeros(n_policy_steps, 1);
    q_target_log = zeros(n_policy_steps, 1);
    qdot_target_log = zeros(n_policy_steps, 1);
    q_l_log = zeros(n_policy_steps, 1);
    q_m_log = zeros(n_policy_steps, 1);
    q_des_log = zeros(n_policy_steps, 1);
    u_ref_log = zeros(n_policy_steps, 1);
    Kp_out_log = zeros(n_policy_steps, 1);
    Kd_out_log = zeros(n_policy_steps, 1);
    p1_applied_log = zeros(n_policy_steps, 1);
    p2_applied_log = zeros(n_policy_steps, 1);
    reward_log = zeros(n_policy_steps, 1);
    action_log = zeros(n_policy_steps, 5);
    
    for k = 1:n_policy_steps
        [q_target, qdot_target] = eval_reference(t, ref);
        
        e_q = q_target - x(3);
        obs_raw = [x(:); q_target; qdot_target; e_q];
        obs = double(obs_raw ./ sim.obs_scales(:));
        
        action_raw = getAction(agent, obs);
        if iscell(action_raw); action_raw = action_raw{1}; end
        action_val = action_raw(:);
        
        Kp_out_target   = sim.Kp_out_range.mid + action_val(1) * sim.Kp_out_range.half;
        Kd_out_target   = sim.Kd_out_range.mid + action_val(2) * sim.Kd_out_range.half;
        p1_target       = sim.p1_range.mid     + action_val(3) * sim.p1_range.half;
        p2_target       = sim.p2_range.mid     + action_val(4) * sim.p2_range.half;
        q_des_delta_tgt = action_val(5) * sim.q_des_delta_max;
        
        ctrl_params.Kp_out = rate_lim_local(ctrl_params.Kp_out, Kp_out_target, sim.Kp_out_rate, sim.Kp_out_range);
        ctrl_params.Kd_out = rate_lim_local(ctrl_params.Kd_out, Kd_out_target, sim.Kd_out_rate, sim.Kd_out_range);
        ctrl_params.p1     = rate_lim_local(ctrl_params.p1,     p1_target,     sim.p1_rate,     sim.p1_range);
        ctrl_params.p2     = rate_lim_local(ctrl_params.p2,     p2_target,     sim.p2_rate,     sim.p2_range);
        
        delta_change = q_des_delta_tgt - ctrl_params.q_des_delta;
        delta_change = max(-sim.q_des_delta_rate, min(sim.q_des_delta_rate, delta_change));
        ctrl_params.q_des_delta = ctrl_params.q_des_delta + delta_change;
        ctrl_params.q_des_delta = max(-sim.q_des_delta_max, min(sim.q_des_delta_max, ctrl_params.q_des_delta));
        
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
        
        q_des_cur = q_target + ctrl_params.q_des_delta;
        u_ref_cmd = params.Kp_outer * (q_des_cur - x(3)) + params.Kd_outer * (qdot_target - x(4));
        u_ref_cmd = max(-5, min(5, u_ref_cmd));
        
        t_log(k) = t;
        q_target_log(k) = q_target;
        qdot_target_log(k) = qdot_target;
        q_l_log(k) = x(3);
        q_m_log(k) = x(1);
        q_des_log(k) = q_des_cur;
        u_ref_log(k) = u_ref_cmd;
        Kp_out_log(k) = ctrl_params.Kp_out;
        Kd_out_log(k) = ctrl_params.Kd_out;
        p1_applied_log(k) = ctrl_params.p1;
        p2_applied_log(k) = ctrl_params.p2;
        action_log(k, :) = action_val';
        
        diverge_count = 0;
        for m = 1:n_inner
            [q_tk, qd_tk] = eval_reference(t, ref);
            q_des_tk = q_tk + ctrl_params.q_des_delta;
            
            [tau_m, ctrl_state] = lowlevel_ctrl(x, q_des_tk, qd_tk, plant, ctrl_name, ...
                                                 ctrl_state, sim.dt, params);
            xdot = sea_dynamics(x, tau_m, plant);
            x = x + xdot * sim.dt;
            t = t + sim.dt;
            
            if any(abs(x) > 20) || any(isnan(x))
                x = zeros(4, 1);
                ctrl_state = [];
                diverge_count = diverge_count + 1;
            end
        end
        
        e_q_end = q_target_log(k) - x(3);
        e_q_end_clipped = max(-2, min(2, e_q_end));
        reward_log(k) = -(e_q_end_clipped^2 + 0.5 * diverge_count) / sim.reward_scale;
    end
    
    data.t                  = t_log;
    data.u_ref              = u_ref_log;
    data.u_ref_applied      = u_ref_log;
    data.q_m                = q_m_log;
    data.q_l                = q_l_log;
    data.q_des              = q_des_log;
    data.q_target_series    = q_target_log;
    data.qdot_target_series = qdot_target_log;
    data.actions            = action_log;
    data.Kp_out_applied     = Kp_out_log;
    data.Kd_out_applied     = Kd_out_log;
    data.p1_applied         = p1_applied_log;
    data.p2_applied         = p2_applied_log;
    data.rewards            = reward_log;
end

% -------------------------------------------------------------------------
function val_new = rate_lim_local(val_old, val_target, max_rate, range_struct)
    delta = val_target - val_old;
    delta = max(-max_rate, min(max_rate, delta));
    val_new = val_old + delta;
    val_new = max(range_struct.mid - range_struct.half, ...
                  min(range_struct.mid + range_struct.half, val_new));
end

% -------------------------------------------------------------------------
function ctrl_name = get_ctrl_name_from_agent_actions(~, sim)
    if sim.p1_range.mid > 50
        ctrl_name = 'SDS_cascade';
    else
        ctrl_name = 'PD_cascade';
    end
end
