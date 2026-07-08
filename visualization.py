import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')


class RLVisualization:
    """
    Визуализация обучения Q-Learning и SARSA.
    """

    def __init__(self, q_learning=None, sarsa=None, env=None, config=None):
        """
        Инициализация визуализации.
        """
        self.q_learning = q_learning
        self.sarsa = sarsa
        self.env = env
        self.map_size = env.map_size if env else 4

        self.colors = {
            'q_learning': 'blue',
            'sarsa': 'green'
        }

        self.labels = {
            'q_learning': 'Q-Learning',
            'sarsa': 'SARSA'
        }

        self.figures = []

    def plot_convergence(self, save_path=None, show=True):
        """
        График сходимости: средняя награда по скользящему окну (100 эпизодов).
        Требование 4.1 (первый пункт) и 4.2 (первый пункт).
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Q-Learning
        if self.q_learning:
            rewards = self.q_learning.history['episode_rewards']
            smoothed = self._moving_average(rewards, 100)
            ax.plot(smoothed, color=self.colors['q_learning'],
                   label='Q-Learning', linewidth=2)
            ax.fill_between(range(len(smoothed)), smoothed, alpha=0.2,
                          color=self.colors['q_learning'])

        # SARSA
        if self.sarsa:
            rewards = self.sarsa.history['episode_rewards']
            smoothed = self._moving_average(rewards, 100)
            ax.plot(smoothed, color=self.colors['sarsa'],
                   label='SARSA', linewidth=2)
            ax.fill_between(range(len(smoothed)), smoothed, alpha=0.2,
                          color=self.colors['sarsa'])

        ax.set_xlabel('Эпизод', fontsize=12)
        ax.set_ylabel('Средняя награда (окно 100)', fontsize=12)
        ax.set_title('Сходимость алгоритмов обучения с подкреплением', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        self.figures.append(fig)

        if save_path:
            fig.savefig(f'{save_path}/convergence.png', dpi=150, bbox_inches='tight')
        if show:
            plt.show()

        return fig

    def plot_epsilon(self, save_path=None, show=True):
        """
        График изменения epsilon.
        Требование 4.1 (четвёртый пункт).
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        if self.q_learning:
            epsilon_hist = self.q_learning.history['epsilon_history']
            ax.plot(epsilon_hist, color=self.colors['q_learning'],
                   label='Q-Learning', linewidth=2)

        if self.sarsa:
            epsilon_hist = self.sarsa.history['epsilon_history']
            ax.plot(epsilon_hist, color=self.colors['sarsa'],
                   label='SARSA', linewidth=2, alpha=0.7)

        ax.set_xlabel('Эпизод', fontsize=12)
        ax.set_ylabel('Epsilon', fontsize=12)
        ax.set_title('Изменение параметра исследования (epsilon)', fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)

        self.figures.append(fig)

        if save_path:
            fig.savefig(f'{save_path}/epsilon.png', dpi=150, bbox_inches='tight')
        if show:
            plt.show()

        return fig

    def plot_q_table_heatmap(self, agent, agent_name, save_path=None, show=True):
        """
        Тепловая карта Q-таблицы.
        Требование 4.1 (второй пункт).
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        q_table = agent.q_table
        n_states, n_actions = q_table.shape

        # Транспонируем для удобства отображения (действия по оси Y)
        im = ax.imshow(q_table.T, cmap='RdYlGn', aspect='auto', interpolation='nearest')

        ax.set_xlabel('Состояние', fontsize=12)
        ax.set_ylabel('Действие', fontsize=12)
        ax.set_title(f'Q-таблица: {agent_name}', fontsize=14)

        # Подписи осей
        ax.set_xticks(range(n_states))
        ax.set_yticks(range(n_actions))
        ax.set_yticklabels(['← (0)', '↓ (1)', '→ (2)', '↑ (3)'])

        # Добавляем значения в ячейки
        for i in range(n_states):
            for j in range(n_actions):
                text = ax.text(i, j, f'{q_table[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=8)

        plt.colorbar(im, ax=ax, label='Q-значение')

        self.figures.append(fig)

        if save_path:
            fig.savefig(f'{save_path}/q_table_{agent_name.lower()}.png',
                       dpi=150, bbox_inches='tight')
        if show:
            plt.show()

        return fig

    def plot_policy(self, agent, agent_name, save_path=None, show=True):
        """
        Визуализация политики на сетке FrozenLake.
        Требование 4.1 (третий пункт) и 4.2 (третий пункт).
        """
        fig, ax = plt.subplots(figsize=(8, 8))

        n = self.map_size
        policy = agent.get_policy()

        # Символы для клеток
        symbols = {
            'S': '🟦',  # Start
            'F': '⬜',  # Frozen
            'H': '⬛',  # Hole
            'G': '🟩',  # Goal
        }

        # Стрелки для действий
        action_arrows = ['←', '↓', '→', '↑']
        action_colors = ['red', 'blue', 'green', 'orange']

        # Отображение сетки
        for state in range(self.env.n_states):
            row, col = self.env.state_to_pos[state]
            info = self.env.get_state_info(state)
            symbol = info['symbol']

            # Заливка клетки
            color = 'lightgray' if symbol == 'F' else 'white'
            if symbol == 'H':
                color = 'darkgray'
            elif symbol == 'G':
                color = 'lightgreen'
            elif symbol == 'S':
                color = 'lightblue'

            rect = patches.Rectangle((col, n - 1 - row), 1, 1,
                                    linewidth=1, edgecolor='black',
                                    facecolor=color)
            ax.add_patch(rect)

            # Отображение символа
            if symbol != 'F':
                ax.text(col + 0.5, n - 0.5 - row, symbol,
                       ha='center', va='center', fontsize=20, fontweight='bold')

            # Отображение действия (стрелка)
            if symbol not in ['H', 'G']:
                action = policy[state]
                arrow = action_arrows[action]

                # Цвет стрелки зависит от значения Q
                q_value = agent.q_table[state, action]
                intensity = min(1.0, abs(q_value) / 5.0)
                color = 'darkred' if q_value > 0 else 'darkblue'

                ax.text(col + 0.5, n - 0.5 - row, arrow,
                       ha='center', va='center', fontsize=24,
                       fontweight='bold', color=color)

        # Настройка осей
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_aspect('equal')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(range(n))
        ax.set_yticklabels(range(n-1, -1, -1))
        ax.grid(True, alpha=0.3)

        ax.set_title(f'Выученная политика: {agent_name}', fontsize=14)

        # Легенда
        legend_elements = [
            patches.Patch(facecolor='lightblue', label='Start (S)'),
            patches.Patch(facecolor='lightgray', label='Frozen (F)'),
            patches.Patch(facecolor='darkgray', label='Hole (H)'),
            patches.Patch(facecolor='lightgreen', label='Goal (G)'),
        ]
        ax.legend(handles=legend_elements, loc='lower left', fontsize=10)

        self.figures.append(fig)

        if save_path:
            fig.savefig(f'{save_path}/policy_{agent_name.lower()}.png',
                       dpi=150, bbox_inches='tight')
        if show:
            plt.show()

        return fig

    def plot_comparison(self, save_path=None, show=True):
        """
        Совместный график сравнения Q-Learning и SARSA.
        Требование 4.2 (второй пункт).
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Сравнение сходимости
        ax1 = axes[0, 0]
        if self.q_learning:
            rewards = self.q_learning.history['episode_rewards']
            smoothed = self._moving_average(rewards, 100)
            ax1.plot(smoothed, color=self.colors['q_learning'],
                    label='Q-Learning', linewidth=2)
        if self.sarsa:
            rewards = self.sarsa.history['episode_rewards']
            smoothed = self._moving_average(rewards, 100)
            ax1.plot(smoothed, color=self.colors['sarsa'],
                    label='SARSA', linewidth=2)
        ax1.set_xlabel('Эпизод')
        ax1.set_ylabel('Средняя награда')
        ax1.set_title('Сравнение сходимости')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Сравнение успешности
        ax2 = axes[0, 1]
        if self.q_learning:
            success = self.q_learning.history['success_rate']
            ax2.plot(range(len(success)), success, color=self.colors['q_learning'],
                    label='Q-Learning', linewidth=2, marker='o', markersize=4)
        if self.sarsa:
            success = self.sarsa.history['success_rate']
            ax2.plot(range(len(success)), success, color=self.colors['sarsa'],
                    label='SARSA', linewidth=2, marker='s', markersize=4)
        ax2.set_xlabel('Эпизод (×100)')
        ax2.set_ylabel('Успешность')
        ax2.set_title('Сравнение успешности')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-0.05, 1.05)

        # 3. Сравнение политик (различия)
        ax3 = axes[1, 0]
        if self.q_learning and self.sarsa:
            q_policy = self.q_learning.get_policy()
            s_policy = self.sarsa.get_policy()
            diff = q_policy != s_policy

            n = self.map_size
            diff_matrix = diff.reshape(n, n)

            im = ax3.imshow(diff_matrix, cmap='RdYlGn', aspect='equal')
            ax3.set_title('Различия в политиках\n(Зелёный = одинаковые, Красный = разные)')
            ax3.set_xlabel('Столбец')
            ax3.set_ylabel('Строка')
            ax3.set_xticks(range(n))
            ax3.set_yticks(range(n))
            plt.colorbar(im, ax=ax3)

        # 4. Сравнение Q-таблиц
        ax4 = axes[1, 1]
        if self.q_learning and self.sarsa:
            q_table = self.q_learning.q_table
            s_table = self.sarsa.q_table
            diff_table = np.abs(q_table - s_table)

            im = ax4.imshow(diff_table.T, cmap='Reds', aspect='auto', interpolation='nearest')
            ax4.set_title('Различия в Q-значениях')
            ax4.set_xlabel('Состояние')
            ax4.set_ylabel('Действие')
            ax4.set_xticks(range(diff_table.shape[0]))
            ax4.set_yticks(range(diff_table.shape[1]))
            ax4.set_yticklabels(['←', '↓', '→', '↑'])
            plt.colorbar(im, ax=ax4, label='|ΔQ|')

        plt.suptitle('Сравнение Q-Learning и SARSA', fontsize=16)
        plt.tight_layout()

        self.figures.append(fig)

        if save_path:
            fig.savefig(f'{save_path}/comparison.png', dpi=150, bbox_inches='tight')
        if show:
            plt.show()

        return fig

    def animate_q_table(self, agent, agent_name, save_path=None, show=True):
        """
        Анимация обновления Q-таблицы в реальном времени.
        Требование 4.1 (пятый пункт, опционально).
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        q_history = agent.history['q_table_history']
        n_states, n_actions = agent.n_states, agent.n_actions

        im = ax.imshow(q_history[0].T, cmap='RdYlGn', aspect='auto',
                       vmin=-1, vmax=5, interpolation='nearest')
        ax.set_xlabel('Состояние')
        ax.set_ylabel('Действие')
        ax.set_title(f'Анимация Q-таблицы: {agent_name}')
        ax.set_yticks(range(n_actions))
        ax.set_yticklabels(['←', '↓', '→', '↑'])
        plt.colorbar(im, ax=ax, label='Q-значение')

        def update(frame):
            q_table = q_history[min(frame, len(q_history)-1)]
            im.set_array(q_table.T)
            ax.set_title(f'{agent_name}: Эпизод {min(frame, len(q_history)-1) * 100}')
            return [im]

        anim = FuncAnimation(fig, update, frames=len(q_history),
                            interval=200, blit=False, repeat=True)

        self.figures.append(fig)

        if save_path:
            anim.save(f'{save_path}/animation_{agent_name.lower()}.gif',
                     writer='pillow', fps=5)
        if show:
            plt.show()

        return anim

    def _moving_average(self, data, window):
        """
        Вычисляет скользящее среднее.
        """
        smoothed = np.zeros(len(data))
        for i in range(len(data)):
            start = max(0, i - window + 1)
            smoothed[i] = np.mean(data[start:i+1])
        return smoothed

    def plot_all(self, save_path=None):
        """
        Создаёт все графики.
        """
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)

        print("\n[Визуализация] Создание всех графиков...")

        # Графики для Q-Learning
        if self.q_learning:
            self.plot_convergence(save_path, show=False)
            self.plot_epsilon(save_path, show=False)
            self.plot_q_table_heatmap(self.q_learning, 'Q-Learning', save_path, show=False)
            self.plot_policy(self.q_learning, 'Q-Learning', save_path, show=False)
            # Анимация (опционально)
            # self.animate_q_table(self.q_learning, 'Q-Learning', save_path, show=False)

        # Графики для SARSA
        if self.sarsa:
            self.plot_q_table_heatmap(self.sarsa, 'SARSA', save_path, show=False)
            self.plot_policy(self.sarsa, 'SARSA', save_path, show=False)

        # Совместные графики
        if self.q_learning and self.sarsa:
            self.plot_comparison(save_path, show=False)

        print(f"[Визуализация] Создано {len(self.figures)} графиков")

        # Показываем все графики вместе
        plt.show()

        return self.figures