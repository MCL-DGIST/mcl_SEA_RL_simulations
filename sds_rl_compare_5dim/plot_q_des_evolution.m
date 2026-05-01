function plot_q_des_evolution(results, controllers)
% Show q_des (policy-shaped) vs q_target (external) for each ref type.
% Reveals when and how policy deviates the reference.

    n_ctrl = length(controllers);
    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    colors = {[0.80 0.20 0.20], [0.20 0.70 0.40]};
    
    figure('Position', [100 100 1300 700]);
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj_cell = results.(name).traj_seed1;
        
        for tt = 1:n_types
            tr = traj_cell{tt, 1};
            
            subplot(n_types, n_ctrl, (tt-1)*n_ctrl + c);
            hold on;
            plot(tr.t, tr.q_target_series, 'k--', 'LineWidth', 1.3, ...
                 'DisplayName', 'q_{target}');
            plot(tr.t, tr.q_des, 'LineWidth', 1.5, 'Color', colors{c}, ...
                 'DisplayName', 'q_{des} (shaped)');
            plot(tr.t, tr.q_l, ':', 'LineWidth', 1.3, 'Color', [0.3 0.3 0.3], ...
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
    
    sgtitle('Policy reference shaping: q_{des} vs q_{target}', 'FontSize', 13);
    saveas(gcf, 'fig_q_des_shaping.png');
end
