function plot_multiref_parameters(results, controllers)
% PLOT_MULTIREF_PARAMETERS  Parameter evolution for each ref type.
% Shows p1 and p2 trajectories — does policy choose different params?

    n_ctrl = length(controllers);
    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    colors = {[0.80 0.20 0.20], [0.20 0.70 0.40]};
    
    p_labels = {
        {'K_p^{inner}', 'K_d^{inner}'};
        {'\omega_n', '\zeta'}
    };
    
    figure('Position', [100 100 1300 700]);
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj_cell = results.(name).traj_seed1;
        lbl = p_labels{c};
        
        % p1 evolution
        subplot(2, n_ctrl, c);
        hold on;
        for tt = 1:n_types
            traj = traj_cell{tt, 1};
            plot(traj.t, traj.p1_applied, 'LineWidth', 1.5, ...
                 'DisplayName', ref_types{tt});
        end
        ylabel(lbl{1}, 'FontSize', 11);
        title(sprintf('%s — p1', strrep(name, '_', ' ')), 'FontWeight', 'bold');
        legend('Location', 'best', 'FontSize', 9);
        grid on;
        
        % p2 evolution
        subplot(2, n_ctrl, n_ctrl + c);
        hold on;
        for tt = 1:n_types
            traj = traj_cell{tt, 1};
            plot(traj.t, traj.p2_applied, 'LineWidth', 1.5, ...
                 'DisplayName', ref_types{tt});
        end
        ylabel(lbl{2}, 'FontSize', 11);
        xlabel('Time [s]');
        title(sprintf('%s — p2', strrep(name, '_', ' ')));
        legend('Location', 'best', 'FontSize', 9);
        grid on;
    end
    
    sgtitle('Policy Parameter Choice per Reference Type', 'FontSize', 13);
    saveas(gcf, 'fig_multiref_params.png');
end
