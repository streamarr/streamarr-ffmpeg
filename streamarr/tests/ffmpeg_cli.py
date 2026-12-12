"""Run the portable FFmpeg binary and capture its stdout."""
import subprocess

TIMEOUT_SECONDS = 120


def ffmpeg_run(ffmpeg, arguments):
    result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"] + arguments,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=TIMEOUT_SECONDS)
    if result.returncode != 0:
        log = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError("FFmpeg exited with %d: %s" % (result.returncode,
                                                          log[0] if log else ""))
    return result.stdout
