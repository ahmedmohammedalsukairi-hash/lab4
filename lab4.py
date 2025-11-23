"""
Temporal-Difference Learning:
- TD(0) prediction
- SARSA (on-policy TD control)
- Q-learning (off-policy TD control)

Compatible with Gymnasium-like envs:
  reset() -> (obs, info)
  step(a) -> (obs, reward, terminated, truncated, info)
"""

import numpy as np

try:
    import gymnasium as gym  # preferred
except ImportError:
    try:
        import gym  # fallback for classic gym
        gymnasium_like = True
    except ImportError:
        gym = None


# ---------------------------------------------------------
# Utility: epsilon-greedy policies
# ---------------------------------------------------------

def epsilon_greedy_action(Q, state, n_actions, epsilon):
    """
    Choose an action using epsilon-greedy strategy based on Q[state].

    Q: (n_states, n_actions) array
    state: current state (int)
    n_actions: number of actions
    epsilon: exploration probability
    """
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    return int(np.argmax(Q[state]))


# ---------------------------------------------------------
# TD(0) prediction: learn V^π for a fixed policy
# ---------------------------------------------------------

def td0_prediction(env,
                   policy,
                   num_episodes=500,
                   alpha=0.1,
                   gamma=0.99):
    """
    TD(0) prediction for a fixed policy.

    Args:
        env: episodic Gym/Gymnasium-like environment with discrete states.
        policy: function mapping state -> action (int).
        num_episodes: number of episodes to sample.
        alpha: step size (learning rate).
        gamma: discount factor.

    Returns:
        V: state-value function as a 1D numpy array.
    """
    n_states = env.observation_space.n
    V = np.zeros(n_states, dtype=float)

    for ep in range(num_episodes):
        state, _ = env.reset()
        done = False

        while not done:
            action = policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # TD(0) target
            if not done:
                td_target = reward + gamma * V[next_state]
            else:
                td_target = reward

            td_error = td_target - V[state]
            V[state] += alpha * td_error

            state = next_state

    return V


# ---------------------------------------------------------
# SARSA (on-policy TD control)
# ---------------------------------------------------------

def sarsa(env,
          num_episodes=1000,
          alpha=0.1,
          gamma=0.99,
          epsilon=0.1):
    """
    SARSA (on-policy TD control) for discrete envs.

    Args:
        env: episodic env with discrete observation_space and action_space.
        num_episodes: number of episodes.
        alpha: learning rate.
        gamma: discount factor.
        epsilon: exploration probability for epsilon-greedy behavior/target policy.

    Returns:
        Q: learned action-value function, shape (n_states, n_actions)
        episode_returns: list of returns for each episode
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions), dtype=float)
    episode_returns = []

    for ep in range(num_episodes):
        state, _ = env.reset()
        action = epsilon_greedy_action(Q, state, n_actions, epsilon)

        done = False
        total_reward = 0.0

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            if not done:
                next_action = epsilon_greedy_action(Q, next_state, n_actions, epsilon)
                td_target = reward + gamma * Q[next_state, next_action]
            else:
                next_action = None
                td_target = reward

            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error

            state = next_state
            action = next_action if next_action is not None else action

        episode_returns.append(total_reward)

    return Q, episode_returns


# ---------------------------------------------------------
# Q-learning (off-policy TD control)
# ---------------------------------------------------------

def q_learning(env,
               num_episodes=1000,
               alpha=0.1,
               gamma=0.99,
               epsilon=0.1):
    """
    Q-learning (off-policy TD control) for discrete envs.

    Args:
        env: episodic env with discrete observation_space and action_space.
        num_episodes: number of episodes.
        alpha: learning rate.
        gamma: discount factor.
        epsilon: exploration probability for behavior policy (epsilon-greedy).

    Returns:
        Q: learned optimal action-value function, shape (n_states, n_actions)
        episode_returns: list of returns for each episode
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    Q = np.zeros((n_states, n_actions), dtype=float)
    episode_returns = []

    for ep in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            # Behavior policy: epsilon-greedy
            action = epsilon_greedy_action(Q, state, n_actions, epsilon)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            # Target uses greedy action (off-policy)
            if not done:
                best_next = np.max(Q[next_state])
                td_target = reward + gamma * best_next
            else:
                td_target = reward

            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error

            state = next_state

        episode_returns.append(total_reward)

    return Q, episode_returns


# ---------------------------------------------------------
# Example usage and comparison on CliffWalking
# ---------------------------------------------------------

if __name__ == "__main__":
    if gym is None:
        print("Gym/Gymnasium not installed. Install with `pip install gymnasium`.")
    else:
        # CliffWalking is a classic example that shows SARSA vs Q-learning differences.
        env = gym.make("CliffWalking-v1", render_mode=None)

        num_episodes = 2000
        alpha = 0.5
        gamma = 1.0
        epsilon = 0.1

        print("Training SARSA...")
        Q_sarsa, returns_sarsa = sarsa(
            env,
            num_episodes=num_episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
        )

        print("Training Q-learning...")
        Q_q, returns_q = q_learning(
            env,
            num_episodes=num_episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
        )

        # Optional: simple console summary
        print("\nFinal average return over last 100 episodes:")
        print("SARSA:      ", np.mean(returns_sarsa[-100:]))
        print("Q-learning: ", np.mean(returns_q[-100:]))

        # If you want plots, uncomment this block:
        """
        import matplotlib.pyplot as plt

        window = 50
        def moving_average(x, w):
            return np.convolve(x, np.ones(w) / w, mode='valid')

        plt.figure(figsize=(10, 5))
        plt.plot(moving_average(returns_sarsa, window), label="SARSA")
        plt.plot(moving_average(returns_q, window), label="Q-learning")
        plt.xlabel("Episode")
        plt.ylabel(f"Return (moving avg, window={window})")
        plt.title("SARSA vs Q-learning on CliffWalking")
        plt.legend()
        plt.tight_layout()
        plt.show()
        """
