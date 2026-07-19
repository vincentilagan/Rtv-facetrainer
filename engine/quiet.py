# RTV-Swapper
# Author: Vincent Ilagan @ Rich Talent Vision, RTV Software Development
"""Silence the noise that MediaPipe and TensorFlow Lite print, so the app's own
log shows only what the scan is doing.

Import this FIRST, before mediapipe or cv2, in any script that loads them. The
values are read once when those C++ libraries start, so setting them later does
nothing.

The loudest line is the 'portable_clearcut_uploader ... FAILED_PRECONDITION' spam.
That is Google's usage-telemetry uploader inside MediaPipe trying to phone home and
failing. It is not ours, it carries no face data, and it was already failing. This
just stops it from flooding the log, and asks it not to run at all.
"""
import os

# glog (the C++ logger MediaPipe uses): 3 = FATAL only, so INFO/WARNING/ERROR,
# including the clearcut upload errors, are dropped.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("GLOG_logtostderr", "0")
os.environ.setdefault("GLOG_stderrthreshold", "3")
# TensorFlow Lite (the XNNPACK delegate message and its friends).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "3")
# Ask MediaPipe not to disable itself waiting on the telemetry, and keep it from
# attempting the upload in the first place.
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", os.environ.get("MEDIAPIPE_DISABLE_GPU", "0"))
os.environ.setdefault("GLOG_alsologtostderr", "0")
