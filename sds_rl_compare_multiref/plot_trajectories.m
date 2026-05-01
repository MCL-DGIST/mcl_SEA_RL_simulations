function plot_trajectories(results, controllers)
% PLOT_TRAJECTORIES  Position tracking + policy u_ref for each controller.
% Two rows per controller: top = positions, bottom = u_ref torque command.

    n_ctrl = length(controllers);
    colors = {[0.80 0.20 0.20], [0.20 0.70 0.40]};
    
    figure('Position', [100 100 950 320 * n_ctrl]);
    
    for c = 1:n_ctrl
        name = controllers{c};
        traj = results.(name).traj_seed1{1};
        
        % ---- Top: position tracking ----
        subplot(n_ctrl, 2, 2*(c-1) + 1);
        hold on;
        plot(traj.t, traj.q_target_series, 'k--', 'LineWidth', 1.5, ...
             'DisplayName', 'q_{target}');
        plot(traj.t, traj.q_l, 'LineWidth', 2.2, 'Color', colors{c}, ...
             'DisplayName', 'q_l (load)');
        ylabel('Position [rad]', 'FontSize', 11);
        title(sprintf('%s — Tracking', strrep(name, '_', ' ')), 'FontSize', 12);
        legend('Location', 'eastoutside', 'FontSize', 10);
        grid on;
        ylim([-0.6, 0.6]);
        if c == n_ctrl, xlabel('Time [s]', 'FontSize', 11); end
        
        % ---- Bottom: u_ref (outer PD's torque command) ----
        subplot(n_ctrl, 2, 2*(c-1) + 2);
        plot(traj.t, traj.u_ref, 'LineWidth', 1.5, 'Color', colors{c});
        ylabel('u_{ref} [Nm]', 'FontSize', 11);
        title(sprintf('%s — Outer PD command', strrep(name, '_', ' ')), 'FontSize', 12);
        grid on;
        ylim([-2.2, 2.2]);
        if c == n_ctrl, xlabel('Time [s]', 'FontSize', 11); end
    end
    
    sgtitle('Sine Tracking — Position and Outer PD Torque Command', 'FontSize', 13);
    saveas(gcf, 'fig_trajectories_uref.png');
end
