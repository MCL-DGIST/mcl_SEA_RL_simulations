function plot_multiref_trajectories(results, controllers)
% PLOT_MULTIREF_TRAJECTORIES  3 ref types × 2 controllers grid.
% Shows tracking for one episode of each ref type.

    n_ctrl = length(controllers);
    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    colors = {[0.80 0.20 0.20], [0.20 0.70 0.40]};
    
    figure('Position', [100 100 1200 700]);
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj_cell = results.(name).traj_seed1;   % {n_types × n_episodes_per_type}
        
        for tt = 1:n_types
            traj = traj_cell{tt, 1};
            
            subplot(n_types, n_ctrl, (tt-1)*n_ctrl + c);
            hold on;
            plot(traj.t, traj.q_target_series, 'k--', 'LineWidth', 1.5, ...
                 'DisplayName', 'q_{target}');
            plot(traj.t, traj.q_l, 'LineWidth', 2.0, 'Color', colors{c}, ...
                 'DisplayName', 'q_l');
            ylabel('Position [rad]');
            if tt == 1
                title(sprintf('%s', strrep(name, '_', ' ')), 'FontWeight', 'bold');
            end
            if c == 1
                text(-0.2, 0.5, ref_types{tt}, 'Units', 'normalized', ...
                     'FontSize', 11, 'FontWeight', 'bold', 'Rotation', 90, ...
                     'HorizontalAlignment', 'center');
            end
            if tt == n_types
                xlabel('Time [s]');
            end
            if tt == 1 && c == 1
                legend('Location', 'best', 'FontSize', 8);
            end
            grid on;
        end
    end
    
    sgtitle('Multi-reference Tracking — Position per Reference Type', 'FontSize', 13);
    saveas(gcf, 'fig_multiref_trajectories.png');
end
