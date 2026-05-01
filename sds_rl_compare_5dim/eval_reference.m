function [q, qdot] = eval_reference(t, ref)
% EVAL_REFERENCE  Returns q_target(t) and qdot_target(t) for given ref struct.

    switch ref.type
        case 'sine'
            w    = 2*pi*ref.f;
            q    = ref.A * sin(w*t + ref.phi);
            qdot = ref.A * w * cos(w*t + ref.phi);
            
        case 'step'
            if t < ref.t_step
                q = 0;   qdot = 0;
            else
                q = ref.A;   qdot = 0;
            end
            
        case 'trapezoid'
            t_up   = ref.t_up;
            t_hold = ref.t_hold;
            t_down = ref.t_down;
            A      = ref.A;
            
            if t < t_up
                q    = A * (t / t_up);
                qdot = A / t_up;
            elseif t < t_up + t_hold
                q    = A;
                qdot = 0;
            elseif t < t_up + t_hold + t_down
                t_local = t - (t_up + t_hold);
                q    = A * (1 - t_local / t_down);
                qdot = -A / t_down;
            else
                q = 0;   qdot = 0;
            end
            
        otherwise
            error('Unknown reference type: %s', ref.type);
    end
end
