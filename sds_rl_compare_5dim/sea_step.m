function [obs, reward, is_done, ls] = sea_step(action, ls, plant, sim, ctrl_name)
% 5-dim action: [Kp_out, Kd_out, p1, p2, q_des_delta_norm]
%   q_des = q_target + q_des_delta

    action = action(:);
    
    % Parameter targets
    Kp_out_target   = sim.Kp_out_range.mid   + action(1) * sim.Kp_out_range.half;
    Kd_out_target   = sim.Kd_out_range.mid   + action(2) * sim.Kd_out_range.half;
    p1_target       = sim.p1_range.mid       + action(3) * sim.p1_range.half;
    p2_target       = sim.p2_range.mid       + action(4) * sim.p2_range.half;
    q_des_delta_tgt = action(5) * sim.q_des_delta_max;   % in [-max, +max]
    
    if isempty(ls.ctrl_params)
        ls.ctrl_params.Kp_out = sim.Kp_out_range.mid;
        ls.ctrl_params.Kd_out = sim.Kd_out_range.mid;
        ls.ctrl_params.p1     = sim.p1_range.mid;
        ls.ctrl_params.p2     = sim.p2_range.mid;
        ls.ctrl_params.q_des_delta = 0;
    end
    
    ls.ctrl_params.Kp_out = rate_limit(ls.ctrl_params.Kp_out, Kp_out_target, sim.Kp_out_rate, sim.Kp_out_range);
    ls.ctrl_params.Kd_out = rate_limit(ls.ctrl_params.Kd_out, Kd_out_target, sim.Kd_out_rate, sim.Kd_out_range);
    ls.ctrl_params.p1     = rate_limit(ls.ctrl_params.p1,     p1_target,     sim.p1_rate,     sim.p1_range);
    ls.ctrl_params.p2     = rate_limit(ls.ctrl_params.p2,     p2_target,     sim.p2_rate,     sim.p2_range);
    
    % q_des_delta rate limit (simpler than range struct — just clamp)
    q_des_delta_rate = sim.q_des_delta_rate;
    delta_change = q_des_delta_tgt - ls.ctrl_params.q_des_delta;
    delta_change = max(-q_des_delta_rate, min(q_des_delta_rate, delta_change));
    ls.ctrl_params.q_des_delta = ls.ctrl_params.q_des_delta + delta_change;
    ls.ctrl_params.q_des_delta = max(-sim.q_des_delta_max, ...
                                      min(sim.q_des_delta_max, ls.ctrl_params.q_des_delta));
    
    params.Kp_outer = ls.ctrl_params.Kp_out;
    params.Kd_outer = ls.ctrl_params.Kd_out;
    switch ctrl_name
        case 'PD_cascade'
            params.Kp_inner = ls.ctrl_params.p1;
            params.Kd_inner = ls.ctrl_params.p2;
        case 'SDS_cascade'
            params.wn       = ls.ctrl_params.p1;
            params.zeta     = ls.ctrl_params.p2;
    end
    
    n_inner = round(1 / sim.policy_rate / sim.dt);
    x = ls.x;
    diverge_count = 0;
    
    for k = 1:n_inner
        [q_target_k, qdot_target_k] = eval_reference(ls.t, ls.ref);
        
        % q_des shaped by policy
        q_des_k = q_target_k + ls.ctrl_params.q_des_delta;
        
        [tau_m, ls.ctrl_state] = lowlevel_ctrl(x, q_des_k, qdot_target_k, ...
                                                plant, ctrl_name, ls.ctrl_state, sim.dt, params);
        
        tau_d = eval_disturbance(ls.t, ls.dist);
        xdot  = sea_dynamics(x, tau_m, plant, tau_d);
        x     = x + xdot * sim.dt;
        ls.t  = ls.t + sim.dt;
        
        if any(abs(x) > 20) || any(isnan(x))
            x = zeros(4, 1);
            ls.ctrl_state = [];
            diverge_count = diverge_count + 1;
        end
    end
    
    ls.x = x;
    
    % Reward based on q_target (NOT q_des!) — this is critical
    [q_target, qdot_target] = eval_reference(ls.t, ls.ref);
    
    x_clamped = max(-20, min(20, x));
    e_q = q_target - x_clamped(3);
    obs_raw = [x_clamped(:); q_target; qdot_target; e_q];
    obs = double(obs_raw ./ sim.obs_scales(:));
    
    e_q_clipped   = max(-2, min(2, e_q));
    tracking_cost = e_q_clipped^2;
    diverge_cost  = 0.5 * diverge_count;
    reward = -(tracking_cost + diverge_cost) / sim.reward_scale;
    
    is_done = (ls.t >= sim.ep_time);
end

% -------------------------------------------------------------------------
function val_new = rate_limit(val_old, val_target, max_rate, range_struct)
    delta = val_target - val_old;
    delta = max(-max_rate, min(max_rate, delta));
    val_new = val_old + delta;
    val_new = max(range_struct.mid - range_struct.half, ...
                  min(range_struct.mid + range_struct.half, val_new));
end
