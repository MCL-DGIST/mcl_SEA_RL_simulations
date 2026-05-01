function [obs, reward, is_done, ls] = sea_step(action, ls, plant, sim, ctrl_name)
% SEA_STEP  2-dim action: [p1_norm, p2_norm] — inner loop parameters only.
% Outer PD gains are fixed (from sim.Kp_outer, sim.Kd_outer).
%   PD_cascade : p1 = Kp_inner, p2 = Kd_inner
%   SDS_cascade: p1 = wn,       p2 = zeta

    action = action(:);
    
    % ---- Parameter targets from policy ----
    p1_target = sim.p1_range.mid + action(1) * sim.p1_range.half;
    p2_target = sim.p2_range.mid + action(2) * sim.p2_range.half;
    
    if isempty(ls.ctrl_params)
        ls.ctrl_params.p1 = sim.p1_range.mid;
        ls.ctrl_params.p2 = sim.p2_range.mid;
    end
    
    ls.ctrl_params.p1 = rate_limit(ls.ctrl_params.p1, p1_target, sim.p1_rate, sim.p1_range);
    ls.ctrl_params.p2 = rate_limit(ls.ctrl_params.p2, p2_target, sim.p2_rate, sim.p2_range);
    
    % Map generic p1/p2 to controller-specific params + fixed outer gains
    params.Kp_outer = sim.Kp_outer;
    params.Kd_outer = sim.Kd_outer;
    switch ctrl_name
        case 'PD_cascade'
            params.Kp_inner = ls.ctrl_params.p1;
            params.Kd_inner = ls.ctrl_params.p2;
        case 'SDS_cascade'
            params.wn       = ls.ctrl_params.p1;
            params.zeta     = ls.ctrl_params.p2;
    end
    
    % ---- Inner loop at 1 kHz ----
    n_inner = round(1 / sim.policy_rate / sim.dt);
    x = ls.x;
    diverge_count = 0;
    
    w_sine = 2*pi*ls.sine.f;
    
    for k = 1:n_inner
        % Target updates at inner rate for smooth feedforward
        q_target_k    = ls.sine.A * sin(w_sine * ls.t + ls.sine.phi);
        qdot_target_k = ls.sine.A * w_sine * cos(w_sine * ls.t + ls.sine.phi);
        
        [tau_m, ls.ctrl_state] = lowlevel_ctrl(x, q_target_k, qdot_target_k, ...
                                                plant, ctrl_name, ls.ctrl_state, sim.dt, params);
        xdot = sea_dynamics(x, tau_m, plant);
        x = x + xdot * sim.dt;
        ls.t = ls.t + sim.dt;
        
        if any(abs(x) > 20) || any(isnan(x))
            x = zeros(4, 1);
            ls.ctrl_state = [];
            diverge_count = diverge_count + 1;
        end
    end
    
    ls.x = x;
    
    % ---- Target at end of policy step ----
    q_target    = ls.sine.A * sin(w_sine * ls.t + ls.sine.phi);
    qdot_target = ls.sine.A * w_sine * cos(w_sine * ls.t + ls.sine.phi);
    
    % Observation (normalized)
    x_clamped = max(-20, min(20, x));
    e_q = q_target - x_clamped(3);
    obs_raw = [x_clamped(:); q_target; qdot_target; e_q];
    obs = double(obs_raw ./ sim.obs_scales(:));
    
    % Reward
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
