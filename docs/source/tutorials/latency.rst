.. _manual-latency:

How to set the latency compensation manually
============================================

Your reamp usually doesn't line up with the input file down to the sample. NAM
corrects for this using the latency: how many samples the output lags the input.
The GUI and Colab trainers measure it automatically, and you usually don't need
to change it. You'll want to set it yourself if:

* The GUI or Colab trainer can't find the response to the impulses in the input
  file, warns you about the latency, or shows you a plot where the black line
  isn't just before the start of the response.
* You're using ``nam-full``, which doesn't measure the latency for you.

Measuring the latency
---------------------

1. Load the input and output files into your DAW or an audio editor on separate
   tracks, both starting at the very beginning of the session. Set the timeline
   to show samples.
2. Find an isolated impulse in the input. The standardized input file has them at
   0:10.5 and 0:11.5 (samples 504,000 and 552,000). If you're using your own
   audio, find (or record) a click that comes after some silence.
3. Zoom in until you can see individual samples, and find where the output
   *first* starts to move in response to the impulse. Don't use the peak, which
   can come later.
4. Subtract the position of the impulse in the input from the position of the
   start of the response in the output.

The result is positive if the output lags the input, and negative if the output
precedes the input (e.g. because your DAW over-compensated).

If in doubt, go lower
---------------------

If the latency you provide is even one sample too *large*, then the output comes
before the input that caused it, and the model is asked to predict the future. If
it's a little too *small*, then the model only has to learn a short delay, which
is much easier. Don't overdo it, though: that delay becomes part of your model.

So, subtract a sample or so from your measurement. The automatic calibration
subtracts 1. For example, if the response to the impulse at 504,000 starts at
504,037, then you measured 37 and can use 36. If it starts at 503,963, then you
measured -37 and can use -38.

Setting the latency
-------------------

The latency must be a whole number of samples.

* **GUI**: Click "Advanced options..." and fill in "Reamp latency". Leave it blank
  to use the automatic calibration. The value is used for all of the output files
  you've picked.
* **Colab**: Set ``latency_samples``. Use ``auto`` for the automatic calibration.
* **nam-full**: Set ``"delay"`` in the ``"common"`` section of your ``data.json``.

In the GUI and Colab, a value that you provide overrides the automatic one. The
alignment plot still shows the *automatic* calibration, so don't use it to check
your own value.
