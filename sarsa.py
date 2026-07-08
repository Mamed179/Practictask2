import numpy as np
from config import TRAINING_CONFIG, RANDOM_SEED


class SARSA:
    """
    Алгоритм SARSA (on-policy).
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
            'q_table_history': [],
            'success_rate': [],
        }

        # Для воспроизводимости
        np.random.seed(RANDOM_SEED)

        print(f"\n[SARSA] Инициализация:")
        print(f"  Состояний: {self.n_states}, Действий: {self.n_actions}")
        print(f"  alpha={self.alpha}, gamma={self.gamma}")
        print(f"  epsilon: {self.epsilon_start} -> {self.epsilon_min}, decay={self.epsilon_decay}")
        print(f"  Эпизодов: {self.n_episodes}")

    def choose_action(self, state, epsilon=None):
        """
        Выбор действия по epsilon-greedy стратегии.
        """
        if epsilon is None:
            epsilon = self.epsilon

        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)

        q_values = self.q_table[state]
        max_q = np.max(q_values)
        best_actions = np.where(q_values == max_q)[0]
        return np.random.choice(best_actions)

    def update_q_table(self, state, action, reward, next_state, next_action):
        """
        Шаг 5: Обновление Q-значения по формуле SARSA.
        Q(s,a) = Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]
        """
        # Текущее Q-значение
        current_q = self.q_table[state, action]

        # Q-значение для следующего действия (реально выбранного)
        next_q = self.q_table[next_state, next_action]

        # TD-цель
        td_target = reward + self.gamma * next_q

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

        # Шаг 2: Выбор первого действия a
        action = self.choose_action(state)

        total_reward = 0
        episode_length = 0
        done = False

        while not done:
            # Шаг 3: Выполнение действия
            next_state, reward, done = self.env.step(action)

            # Шаг 4: Выбор следующего действия a' (даже если эпизод закончится)
            if not done:
                next_action = self.choose_action(next_state)
            else:
                next_action = 0  # placeholder, не используется

            # Шаг 5: Обновление Q (с использованием Q(s',a'))
            self.update_q_table(state, action, reward, next_state, next_action)

            # Шаг 6: Переход
            state = next_state
            action = next_action

            total_reward += reward
            episode_length += 1

        return total_reward, episode_length

    def train(self):
        """
        Шаг 8: Обучение на заданном числе эпизодов.
        """
        print("\n[SARSA] Начало обучения...")

        # Сохраняем начальное состояние Q-таблицы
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

            # Сохраняем Q-таблицу каждые 100 эпизодов
            if (episode + 1) % 100 == 0:
                self.history['q_table_history'].append(self.q_table.copy())

            # Вычисляем успешность за последние 100 эпизодов
            if (episode + 1) % 100 == 0:
                recent_rewards = self.history['episode_rewards'][-100:]
                success_rate = np.mean([1 if r > 0 else 0 for r in recent_rewards])
                self.history['success_rate'].append(success_rate)

                print(f"  Эпизод {episode+1}/{self.n_episodes}, "
                      f"Успешность: {success_rate*100:.1f}%, "
                      f"Epsilon: {self.epsilon:.3f}")

        # Сохраняем финальную Q-таблицу
        self.history['q_table_history'].append(self.q_table.copy())

        print(f"[SARSA] Обучение завершено!")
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
        print(f"\n[SARSA] Оценка политики на {n_episodes} эпизодах...")

        successes = 0
        total_rewards = 0

        original_epsilon = self.epsilon
        self.epsilon = 0.0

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

        self.epsilon = original_epsilon

        success_rate = successes / n_episodes
        avg_reward = total_rewards / n_episodes

        print(f"  Успешность: {success_rate*100:.1f}%")
        print(f"  Средняя награда: {avg_reward:.3f}")

        return success_rate, avg_reward