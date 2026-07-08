import gymnasium as gym
import numpy as np
from config import ENV_NAME, IS_SLIPPERY, RANDOM_SEED


class FrozenLakeEnv:
    """
    Обёртка над средой FrozenLake для удобства использования.
    """

    def __init__(self, map_size=4, is_slippery=True):
        """
        Инициализация среды.
        """
        self.map_size = map_size
        self.is_slippery = is_slippery

        # Создаём среду
        if map_size == 4:
            self.env = gym.make('FrozenLake-v1',
                                is_slippery=is_slippery,
                                render_mode='rgb_array')
        else:
            self.env = gym.make(f'FrozenLake{map_size}x{map_size}-v1',
                                is_slippery=is_slippery,
                                render_mode='rgb_array')

        # Параметры среды
        self.n_states = self.env.observation_space.n
        self.n_actions = self.env.action_space.n

        # Для воспроизводимости
        self.env.reset(seed=RANDOM_SEED)

        # Описание карты
        self.desc = self.env.unwrapped.desc

        # Координаты клеток для визуализации
        self.state_to_pos = {}
        self.pos_to_state = {}
        self._build_mapping()

    def _build_mapping(self):
        """
        Строит отображение между состояниями и координатами.
        """
        n = self.map_size
        for i in range(n):
            for j in range(n):
                state = i * n + j
                self.state_to_pos[state] = (i, j)
                self.pos_to_state[(i, j)] = state

    def reset(self):
        """
        Сброс среды.
        """
        state, _ = self.env.reset()
        return state

    def step(self, action):
        """
        Выполнение действия.
        """
        next_state, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return next_state, reward, done

    def get_state_info(self, state):
        """
        Возвращает информацию о состоянии.
        """
        row, col = self.state_to_pos[state]
        symbol = self.desc[row, col].decode('utf-8')
        return {
            'row': row,
            'col': col,
            'symbol': symbol,
            'is_terminal': symbol in ['H', 'G']
        }

    def get_action_name(self, action):
        """
        Возвращает название действия.
        """
        actions = ['←', '↓', '→', '↑']
        return actions[action]

    def render(self):
        """
        Рендеринг среды.
        """
        return self.env.render()

    def close(self):
        """
        Закрытие среды.
        """
        self.env.close()