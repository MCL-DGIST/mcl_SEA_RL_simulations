function [nte_val, recov_val] = disturbance_rollout_eval(agent, plant_nom, sim, ctrl_name, ref_cfg, dist_cfg, plant_override)
% Roll out policy with specified ref + disturbance + optional plant override.
% ref_cfg: struct with type + params (or string for simple case)
% plant_override: if empty, uses plant_nom for dynamics; else uses this

    if nargin < 7, plant_override = []; end
    
    if isprop(agent, 'UseExplorationPolicy')
        agent.UseExplorationPolicy = false;
    end
    
    % Real plant for dynamics
    if isempty(plant_override)
        plant_dyn = plant_nom;
    else
        plant_dyn = plant_override;
    end
    
    % Parse ref_cfg
    if ischar(ref_cfg) || isstring(ref_cfg)
        % Simple case: "sine"/"step"/"trapezoid" — use default amplitudes
        ref.type = char(ref_cfg);
        switch ref.type
            case 'sine'
                ref.A   = sim.sine.A_fixed;
                ref.f   = sim.sine.f_fixed;
                ref.phi = 0;
            case 'step'
                ref.A       = 0.25;  ref.t_step = 0.5;
            case 'trapezoid'
                ref.A       = 0.25;
                ref.t_up    = 0.3;  ref.t_hold = 2.0;  ref.t_down = 0.3;
        end
    else
        ref = ref_cfg;
    end
    
    x = zeros(4, 1);
    t = 0;
    ctrl_state = [];
    ctrl_params.Kp_out = sim.Kp_out_range.mid;
    ctrl_params.Kd_out = sim.Kd_out_range.mid;
    ctrl_params.p1     = sim.p1_range.mid;
    ctrl_params.p2     = sim.p2_range.mid;
    
    n_policy_steps = round(sim.ep_time * sim.policy_rate);
    n_inner = round(1 / sim.policy_rate / sim.dt);
    
    t_log = zeros(n_policy_steps, 1);
    q_target_log = zeros(n_policy_steps, 1);
    err_log = zeros(n_policy_steps, 1);
    
    for k = 1:n_policy_steps
        [q_target, qdot_target] = eval_reference(t, ref);
        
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
        
        ctrl_params.Kp_out = rate_lim_l(ctrl_params.Kp_out, Kp_out_tgt, sim.Kp_out_rate, sim.Kp_out_range);
        ctrl_params.Kd_out = rate_lim_l(ctrl_params.Kd_out, Kd_out_tgt, sim.Kd_out_rate, sim.Kd_out_range);
        ctrl_params.p1     = rate_lim_l(ctrl_params.p1,     p1_tgt,     sim.p1_rate,     sim.p1_range);
        ctrl_params.p2     = rate_lim_l(ctrl_params.p2,     p2_tgt,     sim.p2_rate,     sim.p2_range);
        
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
        
        t_log(k) = t;
        q_target_log(k) = q_target;
        err_log(k) = q_target - x(3);
        
        for m = 1:n_inner
            [q_tk, qd_tk] = eval_reference(t, ref);
            % Nominal compensation, real dynamics
            [tau_m, ctrl_state] = lowlevel_ctrl(x, q_tk, qd_tk, plant_nom, ctrl_name, ...
                                                 ctrl_state, sim.dt, params);
            tau_d = eval_disturbance(t, dist_cfg);
            xdot = sea_dynamics(x, tau_m, plant_dyn, tau_d);
            x = x + xdot * sim.dt;
            t = t + sim.dt;
            
            if any(abs(x) > 20) || any(isnan(x))
                x = zeros(4, 1);
                ctrl_state = [];
            end
        end
    end
    
    q_range = 2 * max(abs(q_target_log));
    if q_range < 1e-6, q_range = 0.3; end
    nte_val = mean(abs(err_log)) / q_range;
    
    if isfield(dist_cfg, 't_on') && dist_cfg.A ~= 0
        idx_post = find(t_log >= dist_cfg.t_on);
        threshold = 0.02;
        recov_idx = idx_post(find(abs(err_log(idx_post)) < threshold, 1, 'first'));
        if isempty(recov_idx)
            recov_val = sim.ep_time - dist_cfg.t_on;
        else
            recov_val = t_log(recov_idx) - dist_cfg.t_on;
        end
    else
        recov_val = 0;
    end
end

% -------------------------------------------------------------------------
function val_new = rate_lim_l(val_old, val_target, max_rate, range_struct)
    delta = val_target - val_old;
    delta = max(-max_rate, min(max_rate, delta));
    val_new = val_old + delta;
    val_new = max(range_struct.mid - range_struct.half, ...
                  min(range_struct.mid + range_struct.half, val_new));
end
