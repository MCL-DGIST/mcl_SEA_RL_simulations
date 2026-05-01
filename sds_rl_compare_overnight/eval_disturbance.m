function tau_d = eval_disturbance(t, dist)
% EVAL_DISTURBANCE  Return disturbance torque at time t.

    if t < dist.t_on
        tau_d = 0;
        return;
    end
    
    switch dist.type
        case 'none'
            tau_d = 0;
        case 'step'
            tau_d = dist.A;
        case 'sine'
            tau_d = dist.A * sin(2*pi*dist.f*(t - dist.t_on));
        otherwise
            tau_d = 0;
    end
end
