import contextlib
import io
import warnings

# gym 0.26 is unmaintained: on import it prints a "please migrate to gymnasium" notice (via gym_notices), and its
# env checker emits a np.bool8 DeprecationWarning on every step check. Both are known and only clutter training
# output, so silence exactly these two here. The real fix is migrating to gymnasium.
with contextlib.redirect_stderr(io.StringIO()):
    import gym  # noqa: F401
warnings.filterwarnings("ignore", message=r".*np\.bool8.*", category=DeprecationWarning)
# The showcase window sets its own playback speed, so the env's missing render_fps is irrelevant.
warnings.filterwarnings("ignore", message=r".*No render fps was declared.*")
