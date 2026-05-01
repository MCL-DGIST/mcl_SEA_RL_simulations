function [obs, ls_init] = sea_reset(sim)
% SEA_RESET  Fixed sine with random phase, 7-dim normalized observation.

    ls_init.sine.A   = sim.sine.A_fixed;
    ls_init.sine.f   = sim.sine.f_fixed;
    ls_init.sine.phi = 2 * pi * rand();
    
    ls_init.x           = zeros(4, 1);
    ls_init.t           = 0;
    ls_init.ctrl_state  = [];
    ls_init.ctrl_params = [];
    
    w = 2*pi*ls_init.sine.f;
    q_target_0    = ls_init.sine.A * sin(ls_init.sine.phi);
    qdot_target_0 = ls_init.sine.A * w * cos(ls_init.sine.phi);
    e_q_0         = q_target_0 - 0;
    
    obs_raw = [ls_init.x(:); q_target_0; qdot_target_0; e_q_0];
    obs = double(obs_raw ./ sim.obs_scales(:));
end
