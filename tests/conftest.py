import os
import tempfile

# Agents resolve artifact dirs (agents/, measurements/, runs/) from cwd at import time.
# Switch cwd before any test module imports them, so tests never touch real artifacts.
os.chdir(tempfile.mkdtemp(prefix="aclarel-tests-"))
