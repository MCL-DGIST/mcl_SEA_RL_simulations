function plot_multiref_parameters_4dim(results, controllers)
% PLOT_MULTIREF_PARAMETERS_4DIM  4 params × ref types grid per controller.

    n_ctrl = length(controllers);
    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    
    p_labels_inner = {
        {'K_p^{inner}', 'K_d^{inner}'};
        {'\omega_n', '\zeta'}
    };
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj_cell = results.(name).traj_seed1;
        lbl_in = p_labels_inner{c};
        
        figure('Position', [100 100 1300 700]);
        
        % Row 1: Kp_out, Kd_out
        subplot(4, 1, 1); hold on;
        for tt = 1:n_types
            tr = traj_cell{tt, 1};
            plot(tr.t, tr.Kp_out_applied, 'LineWidth', 1.4, 'DisplayName', ref_types{tt});
        end
        ylabel('K_p^{out}'); title(sprintf('%s — Outer Kp', strrep(name, '_', ' ')));
        legend('Location', 'eastoutside'); grid on;
        
        subplot(4, 1, 2); hold on;
        for tt = 1:n_types
            tr = traj_cell{tt, 1};
            plot(tr.t, tr.Kd_out_applied, 'LineWidth', 1.4, 'DisplayName', ref_types{tt});
        end
        ylabel('K_d^{out}'); title('Outer Kd');
        legend('Location', 'eastoutside'); grid on;
        
        % Row 2: inner p1, p2
        subplot(4, 1, 3); hold on;
        for tt = 1:n_types
            tr = traj_cell{tt, 1};
            plot(tr.t, tr.p1_applied, 'LineWidth', 1.4, 'DisplayName', ref_types{tt});
        end
        ylabel(lbl_in{1}); title(sprintf('Inner %s', lbl_in{1}));
        legend('Location', 'eastoutside'); grid on;
        
        subplot(4, 1, 4); hold on;
        for tt = 1:n_types
            tr = traj_cell{tt, 1};
            plot(tr.t, tr.p2_applied, 'LineWidth', 1.4, 'DisplayName', ref_types{tt});
        end
        ylabel(lbl_in{2}); xlabel('Time [s]'); title(sprintf('Inner %s', lbl_in{2}));
        legend('Location', 'eastoutside'); grid on;
        
        sgtitle(sprintf('%s — All 4 policy parameters per reference type', ...
                        strrep(name, '_', ' ')), 'FontSize', 13);
        saveas(gcf, sprintf('fig_params_4dim_%s.png', name));
    end
end
