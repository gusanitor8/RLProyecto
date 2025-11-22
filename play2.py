import gymnasium as gym
import numpy as np
import torch
import cv2
import imageio
import random

from train_galaxian import ConvDQN, preprocess_frame


def play(model_path, output_path="output.mp4", img_size=84, stack_frames=4, device="cpu", seed=74515283):

    # Optionally set seeds for reproducibility
    # random int
    seed = seed if seed is not None else random.randint(0, 99999999)
    if seed is not None:
        print("seed")
        print(seed)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)    
        if torch.cuda.is_available():
            
            torch.cuda.manual_seed_all(seed)
        # Make cuDNN deterministic where possible (may slow down)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Load env
    env = gym.make("ALE/Galaxian-v5", render_mode="rgb_array")
    if seed is not None:
        try:
            # Seed the env's action space and internal RNGs where supported
            env.action_space.seed(seed)
        except Exception:
            pass
    n_actions = env.action_space.n

    # Load model
    model = ConvDQN(stack_frames, n_actions).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Modelo cargado ✔")

    # Init video writer
    frames_video = []

    # Reset environment (pass seed to reset for Gymnasium compatibility)
    if seed is not None:
        try:
            obs, _ = env.reset(seed=seed)
        except TypeError:
            # Some env wrappers / versions may not accept seed on reset
            obs, _ = env.reset()
    else:
        obs, _ = env.reset()
    episode_reward = 0.0

    # Build initial frame stack
    frame = obs
    processed = preprocess_frame(frame, img_size)
    stack = [processed for _ in range(stack_frames)]

    done = False

    while not done:
        # Select action (greedy)
        state_arr = np.stack(stack, axis=0)
        state_t = torch.from_numpy(state_arr).unsqueeze(0).to(device).float() / 255.0
        q_vals = model(state_t)
        action = int(q_vals.argmax().item())

        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        # Update frame stack
        processed = preprocess_frame(obs, img_size)
        stack.append(processed)
        stack.pop(0)

        # Add raw frame to video buffer
        frame_rgb = env.render()
        frames_video.append(frame_rgb)

    print(f"Recompensa del episodio: {episode_reward}")

    # Save MP4
    imageio.mimsave(output_path, frames_video, fps=30)
    print(f"Video guardado en {output_path} ✔")


if __name__ == "__main__":
    play("checkpoints/dqn_galaxian_2050000.pth", "videos/galaxian_run.mp4")