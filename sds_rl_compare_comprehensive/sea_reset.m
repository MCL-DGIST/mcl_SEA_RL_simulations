function [obs, ls_init] = sea_reset(sim, plant_nom)
% Reset with full randomization:
%   - reference type (sine/step/trapezoid)
%   - disturbance profile (none/step/sine)
%   - plant mismatch (Jl, Bl scaled random within range)

    % --- Reference ---
    r = rand();
    if r < 1/3
        ls_init.ref.type = 'sine';
        ls_init.ref.A   = sim.sine.A_fixed;
        ls_init.ref.f   = sim.sine.f_fixed;
        ls_init.ref.phi = 2 * pi * rand();
    elseif r < 2/3
        ls_init.ref.type = 'step';
        sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
        ls_init.ref.A       = sgn * (0.15 + 0.15 * rand());
        ls_init.ref.t_step  = 0.5;
    else
        ls_init.ref.type = 'trapezoid';
        sgn = sign(rand() - 0.5);  if sgn == 0, sgn = 1; end
        ls_init.ref.A       = sgn * (0.15 + 0.15 * rand());
        ls_init.ref.t_up    = 0.3;
        ls_init.ref.t_hold  = 2.0;
        ls_init.ref.t_down  = 0.3;
    end
    
    % --- Disturbance ---
    if isfield(sim, 'dist') && sim.dist.enable
        d_type_roll = rand();
        if d_type_roll < 0.3
            ls_init.dist.type = 'none';
            ls_init.dist.A = 0;
            ls_init.dist.t_on = inf;
        elseif d_type_roll < 0.7
            ls_init.dist.type = 'step';
            ls_init.dist.A    = (2*rand() - 1) * sim.dist.max_amp;
            ls_init.dist.t_on = 0.5 + 1.5 * rand();
        else
            ls_init.dist.type = 'sine';
            ls_init.dist.A    = (2*rand() - 1) * sim.dist.max_amp;
            ls_init.dist.f    = 0.5 + 4 * rand();
            ls_init.dist.t_on = 0.5 + 1.0 * rand();
        end
    else
        ls_init.dist.type = 'none';
        ls_init.dist.A = 0;
        ls_init.dist.t_on = inf;
    end
    
    % --- Plant mismatch ---
    if isfield(sim, 'plant_rand') && sim.plant_rand.enable
        Jl_factor = sim.plant_rand.Jl_range(1) + ...
                    (sim.plant_rand.Jl_range(2) - sim.plant_rand.Jl_range(1)) * rand();
        Bl_factor = sim.plant_rand.Bl_range(1) + ...
                    (sim.plant_rand.Bl_range(2) - sim.plant_rand.Bl_range(1)) * rand();
        ls_init.plant = plant_nom;
        ls_init.plant.Jl = Jl_factor * plant_nom.Jl;
        ls_init.plant.Bl = Bl_factor * plant_nom.Bl;
    else
        ls_init.plant = plant_nom;
    end
    
    ls_init.x           = zeros(4, 1);
    ls_init.t           = 0;
    ls_init.ctrl_state  = [];
    ls_init.ctrl_params = [];
    
    [q0, qd0] = eval_reference(0, ls_init.ref);
    e_q_0 = q0 - 0;
    
    obs_raw = [ls_init.x(:); q0; qd0; e_q_0];
    obs = double(obs_raw ./ sim.obs_scales(:));
end
