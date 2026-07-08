import numpy as np
from config import TRAINING_CONFIG, RANDOM_SEED


class QLearning:
    """
    Алгоритм Q-Learning (off-policy).
    """

    def __init__(self, env, config=None):
        """
        Шаг 1: Инициализация Q-таблицы нулями и параметров.
        """
        if config is None:
            config = TRAINING_CONFIG

        self.env = env
        self.n_states = env.n_states
        self.n_actions = env.n_actions

        # Параметры
        self.alpha = config['alpha']
        self.gamma = config['gamma']
        self.epsilon_start = config['epsilon_start']
        self.epsilon_min = config['epsilon_min']
        self.epsilon_decay = config['epsilon_decay']
        self.n_episodes = config['n_episodes']
        self.window_size = config['window_size']

        # Q-таблица: [states x actions]
        self.q_table = np.zeros((self.n_states, self.n_actions))

        # Текущий epsilon
        self.epsilon = self.epsilon_start

        # История для визуализации
        self.history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'epsilon_history': [],
            'q_table_history': [],  # для анимации (каждые N эпизодов)
            'success_rate': [],
        }

        # Для воспроизводимости
        np.random.seed(RANDOM_SEED)

        print(f"[Q-Learning] Инициализация:")
        print(f"  Состояний: {self.n_states}, Действий: {self.n_actions}")
        print(f"  alpha={self.alpha}, gamma={self.gamma}")
        print(f"  epsilon: {self.epsilon_start} -> {self.epsilon_min}, decay={self.epsilon_decay}")
        print(f"  Эпизодов: {self.n_episodes}")

    def choose_action(self, state, epsilon=None):
        """
        Шаг 3: Выбор действия по epsilon-greedy стратегии.
        """
        if epsilon is None:
            epsilon = self.epsilon

        # Случайное действие
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)

        # Жадное действие (с учётом возможных одинаковых значений)
        q_values = self.q_table[state]
        max_q = np.max(q_values)
        # Если несколько действий имеют одинаковое Q-значение, выбираем случайное
        best_actions = np.where(q_values == max_q)[0]
        return np.random.choice(best_actions)

    def update_q_table(self, state, action, reward, next_state):
        """
        Шаг 5: Обновление Q-значения по формуле Q-Learning.
        Q(s,a) = Q(s,a) + alpha * [r + gamma * max(Q(s',a')) - Q(s,a)]
        """
        # Текущее Q-значение
        current_q = self.q_table[state, action]

        # Максимальное Q-значение в следующем состоянии
        next_max_q = np.max(self.q_table[next_state])

        # TD-цель
        td_target = reward + self.gamma * next_max_q

        # TD-ошибка
        td_error = td_target - current_q

        # Обновление Q
        self.q_table[state, action] += self.alpha * td_error

        return td_error

    def train_episode(self):
        """
        Шаги 2-6: Один эпизод обучения.
        """
        # Шаг 2: Начало эпизода
        state = self.env.reset()
        total_reward = 0
        episode_length = 0
        done = False

        while not done:
            # Шаг 3: Выбор действия
            action = self.choose_action(state)

            # Шаг 4: Выполнение действия
            next_state, reward, done = self.env.step(action)

            # Шаг 5: Обновление Q (с использованием max)
            self.update_q_table(state, action, reward, next_state)

            # Шаг 6: Переход
            state = next_state
            total_reward += reward
            episode_length += 1

        return total_reward, episode_length

    def train(self):
        """
        Шаг 8: Обучение на заданном числе эпизодов.
        """
        print("\n[Q-Learning] Начало обучения...")

        # Сохраняем начальное состояние Q-таблицы для анимации
        self.history['q_table_history'].append(self.q_table.copy())

        for episode in range(self.n_episodes):
            # Обучаем эпизод
            total_reward, episode_length = self.train_episode()

            # Сохраняем историю
            self.history['episode_rewards'].append(total_reward)
            self.history['episode_lengths'].append(episode_length)
            self.history['epsilon_history'].append(self.epsilon)

            # Шаг 7: Уменьшение epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            # Сохраняем Q-таблицу каждые 100 эпизодов для анимации
            if (episode + 1) % 100 == 0:
                self.history['q_table_history'].append(self.q_table.copy())

            # Вычисляем успешность за последние 100 эпизодов
            if (episode + 1) % 100 == 0:
                recent_rewards = self.history['episode_rewards'][-100:]
                success_rate = np.mean([1 if r > 0 else 0 for r in recent_rewards])
                self.history['success_rate'].append(success_rate)

                # Прогресс
                print(f"  Эпизод {episode+1}/{self.n_episodes}, "
                      f"Успешность: {success_rate*100:.1f}%, "
                      f"Epsilon: {self.epsilon:.3f}")

        # Сохраняем финальную Q-таблицу
        self.history['q_table_history'].append(self.q_table.copy())

        print(f"[Q-Learning] Обучение завершено!")
        print(f"  Лучшая успешность: {max(self.history['success_rate'])*100:.1f}%")

        return self.q_table

    def get_policy(self):
        """
        Возвращает оптимальную политику (жадную).
        """
        policy = np.argmax(self.q_table, axis=1)
        return policy

    def evaluate(self, n_episodes=1000, render=False):
        """
        Оценка выученной политики.
        """
        print(f"\n[Q-Learning] Оценка политики на {n_episodes} эпизодах...")

        successes = 0
        total_rewards = 0

        # Сохраняем исходный epsilon
        original_epsilon = self.epsilon
        self.epsilon = 0.0  # Жадная политика

        for _ in range(n_episodes):
            state = self.env.reset()
            done = False
            episode_reward = 0

            while not done:
                action = self.choose_action(state)
                next_state, reward, done = self.env.step(action)
                state = next_state
                episode_reward += reward

            total_rewards += episode_reward
            if episode_reward > 0:
                successes += 1

        # Восстанавливаем epsilon
        self.epsilon = original_epsilon

        success_rate = successes / n_episodes
        avg_reward = total_rewards / n_episodes

        print(f"  Успешность: {success_rate*100:.1f}%")
        print(f"  Средняя награда: {avg_reward:.3f}")

        return success_rate, avg_reward