"""Watching an agent during training: greedy episodes in a game window with a progress overlay."""

MIN_WINDOW_WIDTH = 600


def render_milestones(total_evaluations, render_every):
    """Evaluations after which to show an episode: the start (untrained agent) and every `render_every` of training."""
    if not 0 < render_every <= 1:
        raise ValueError(f"render_every must be in (0, 1], got {render_every}")
    steps = max(1, round(1 / render_every))
    return {round(k * total_evaluations / steps) for k in range(steps + 1)}


class Showcase:
    """A pygame window that plays greedy episodes and overlays where in training the agent is.

    It plays in its own env (render_mode='rgb_array'), separate from training and evaluation, so watching never
    changes the metrics. Keys: Up/Down double/halve the playback speed, 0 removes the limit; closing the window stops
    further showcases while training continues.
    """

    def __init__(self, title, fps=60):
        self.title = title
        self.fps = fps
        self.closed = False
        self._screen = None
        self._clock = None
        self._font = None
        self._scale = 1

    def play(self, env, agent, caption):
        """Play one greedy episode; returns its return (None if the window was closed)."""
        state, _ = env.reset()
        done = truncated = False
        total_reward, step = 0.0, 0
        while not (done or truncated):
            if self.closed:
                return None
            action, _ = agent.act(state, greedily=True)
            state, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            step += 1
            self._draw(env.render(), [caption, f"step {step}   return {total_reward:.0f}   speed {self._speed_label()}  (Up/Down, 0 = max)"])
        return total_reward

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.display.quit()
            self._screen = None

    def _speed_label(self):
        return "max" if not self.fps else f"{self.fps:g} fps"

    def _draw(self, frame, lines):
        import pygame

        if self._screen is None:
            pygame.display.init()
            pygame.font.init()
            height, width = frame.shape[:2]
            # Atari frames are 160x210: scale small frames up so the overlay text stays readable.
            self._scale = max(1, -(-MIN_WINDOW_WIDTH // width))
            self._screen = pygame.display.set_mode((width * self._scale, height * self._scale))
            pygame.display.set_caption(self.title)
            self._clock = pygame.time.Clock()
            self._font = pygame.font.SysFont(None, 22)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.closed = True
                self.close()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    self.fps = (self.fps or 240) * 2 if self.fps else 0
                elif event.key == pygame.K_DOWN:
                    self.fps = max(1, (self.fps or 240) // 2)
                elif event.key in (pygame.K_0, pygame.K_KP0):
                    self.fps = 0

        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        if self._scale > 1:
            surface = pygame.transform.scale(surface, self._screen.get_size())
        self._screen.blit(surface, (0, 0))
        # Bottom of the window: Atari games show their score at the top.
        texts = [self._font.render(line, True, (255, 255, 255)) for line in lines]
        y = self._screen.get_height() - sum(t.get_height() + 6 for t in texts) - 4
        for text in texts:
            backdrop = pygame.Surface((text.get_width() + 10, text.get_height() + 4), pygame.SRCALPHA)
            backdrop.fill((0, 0, 0, 170))
            self._screen.blit(backdrop, (4, y))
            self._screen.blit(text, (9, y + 2))
            y += text.get_height() + 6
        pygame.display.flip()
        self._clock.tick(self.fps or 0)
