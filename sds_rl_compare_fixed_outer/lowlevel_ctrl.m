function [tau_m, ctrl_state] = lowlevel_ctrl(x, q_target, qdot_target, plant, ctrl_name, ctrl_state, dt, params)
% LOWLEVEL_CTRL
%   Outer loop: fixed PD impedance (designed by us, not learned)
%   Inner loop: policy-tuned
%     PD_cascade : policy sets Kp_inner, Kd_inner
%     SDS_cascade: policy sets wn, zeta

    q_m  = x(1);  qd_m = x(2);
    q_l  = x(3);  qd_l = x(4);
    tau_s = plant.Ks * (q_m - q_l);
    
    % ---- FIXED outer PD: computes u_ref from tracking error ----
    % Uses qdot_target for feedforward-like term to improve tracking
    e_q     = q_target    - q_l;
    edot_q  = qdot_target - qd_l;
    u_ref   = params.Kp_outer * e_q + params.Kd_outer * edot_q;
    u_ref   = max(-5, min(5, u_ref));
    
    % ---- Motor and load compensation (common) ----
    tau_motor = tau_s + plant.Bm * qd_m;
    tau_load  = (plant.Jm / plant.Jl) * tau_s ...
              - (plant.Jm * plant.Bl / plant.Jl) * qd_l;
    
    switch ctrl_name
        case 'PD_cascade'
            if isempty(ctrl_state)
                ctrl_state.tau_s_prev = tau_s;
            end
            
            tau_s_dot = (tau_s - ctrl_state.tau_s_prev) / dt;
            tau_s_dot = max(-200, min(200, tau_s_dot));
            ctrl_state.tau_s_prev = tau_s;
            
            tau_pd_inner = params.Kp_inner * (u_ref - tau_s) ...
                         - params.Kd_inner * tau_s_dot;
            
            tau_m = tau_pd_inner + tau_motor + tau_load;
            
        case 'SDS_cascade'
            if isempty(ctrl_state)
                ctrl_state.u_filt     = 0;
                ctrl_state.u_filt_dot = 0;
                ctrl_state.tau_s_prev = tau_s;
            end
            
            wn   = params.wn;
            zeta = params.zeta;
            
            u_filt_ddot = wn^2 * (u_ref - ctrl_state.u_filt) ...
                        - 2*zeta*wn * ctrl_state.u_filt_dot;
            ctrl_state.u_filt_dot = ctrl_state.u_filt_dot + u_filt_ddot * dt;
            ctrl_state.u_filt     = ctrl_state.u_filt     + ctrl_state.u_filt_dot * dt;
            ctrl_state.u_filt     = max(-5,   min(5,   ctrl_state.u_filt));
            ctrl_state.u_filt_dot = max(-500, min(500, ctrl_state.u_filt_dot));
            
            u = ctrl_state.u_filt;
            
            tau_s_dot = (tau_s - ctrl_state.tau_s_prev) / dt;
            tau_s_dot = max(-200, min(200, tau_s_dot));
            ctrl_state.tau_s_prev = tau_s;
            
            tau_design = (plant.Jm / plant.Ks) * ...
                         (wn^2 * u - 2*zeta*wn * tau_s_dot - wn^2 * tau_s);
            
            tau_m = tau_design + tau_motor + tau_load;
            
        otherwise
            error('Unknown controller: %s', ctrl_name);
    end
    
    tau_m_max = 2.0;
    tau_m = max(-tau_m_max, min(tau_m_max, tau_m));
end
