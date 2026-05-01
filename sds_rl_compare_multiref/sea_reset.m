function [obs, ls_init] = sea_reset(sim)
% SEA_RESET  Select random reference type; policy does NOT see ref type.
% Reference types: 'sine', 'step', 'trapezoid' (uniform 1/3 each)

    % --- Choose reference type uniformly ---
    r = rand();
    if r < 1/3
        ls_init.ref.type = 'sine';
        ls_init.ref.A   = sim.sine.A_fixed;
        ls_init.ref.f   = sim.sine.f_fixed;
        ls_init.ref.phi = 2 * pi * rand();
    elseif r < 2/3
        ls_init.ref.type = 'step';
        sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
        ls_init.ref.A       = sgn * (0.15 + 0.15 * rand());   % [0.15, 0.30] signed
        ls_init.ref.t_step  = 0.5;
    else
        ls_init.ref.type = 'trapezoid';
        sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
        ls_init.ref.A       = sgn * (0.15 + 0.15 * rand());
        ls_init.ref.t_up    = 0.3;
        ls_init.ref.t_hold  = 2.0;
        ls_init.ref.t_down  = 0.3;
    end
    
    ls_init.x           = zeros(4, 1);
    ls_init.t           = 0;
    ls_init.ctrl_state  = [];
    ls_init.ctrl_params = [];
    
    % Initial target
    [q0, qd0] = eval_reference(0, ls_init.ref);
    e_q_0 = q0 - 0;
    
    obs_raw = [ls_init.x(:); q0; qd0; e_q_0];
    obs = double(obs_raw ./ sim.obs_scales(:));
end
