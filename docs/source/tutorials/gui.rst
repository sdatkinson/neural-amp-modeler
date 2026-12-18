Training locally with the GUI
=============================

After installing NAM locally, you can launch the GUI trainer from a terminal 
with:

.. code-block:: console

    $ nam

You'll see a GUI like this:

.. image:: media/gui/gui.png
    :scale: 30 %

Start by pressing the "Download input file" button to be taken to download the 
audio you'll reamp through your gear to make your model,
`input.wav <https://drive.google.com/file/d/1KbaS4oXXNEuh2aCPLwKrPdf5KFOjda8G/view?usp=sharing>`_.
Reamp this through the gear that you want to model and render the output as a
WAVE file. Be sure to match the sample rate (48k) and bit depth (24-bit) of the 
input file. Also, be sure that your render matches the length of the input file.
An example can be found here:
`output.wav <https://drive.google.com/file/d/1NrpQLBbCDHyu0RPsne4YcjIpi5-rEP6w/view?usp=sharing>`_.

Return to the trainer and pick the input and output files as well as where you
want your model to be saved.

.. note:: To train a batch of models, pick all of their reamp (output) files.

Once you've selected these, then the "Train" button should become available:

.. image:: media/gui/ready-to-train.png
    :scale: 30 %

Click "Train", and the program will check your files for any problems, then
start training.

Some recording setups will have round-trip latency that should be accounted for.
Some DAWs might attempt to compensate for this but can overcompensate. 
The trainer will automatically attempt to line up the input and output audio. To 
help with this, the input file has two impulses near its beginning that are used
to help with alignment. The trainer will attempt to identify the response to
these in the output. You'll see a plot showing where it thinks that the output
first reacted to the input (black dashed line) as well as the two responses
overlaid with each other. You should see that they overlap and that the black
line is just before the start of the response, like this:

.. image:: media/gui/impulse-responses.png
    :scale: 50 %

Close this figure, and then you will see training proceed. At the end, you'll
see a plot that compares the model's prediction against your recording:

.. image:: media/gui/result.png
    :scale: 30 %

Close that plot, and your model will be saved. To use it, point 
`the plugin <https://github.com/sdatkinson/NeuralAmpModelerPlugin>`_ at the file
and you're good to go!

Prefill trainer settings
^^^^^^^^^^^^^^^^^^^^^^^^

To prefill trainer fields on startup, add a ``trainer_defaults`` object to
``nam/train/gui/_resources/settings.json`` inside your checkout or Python
installation. Create the UTF-8 JSON file if needed or add the object alongside
existing settings. Each field is optional:

.. code-block:: json

    {
        "trainer_defaults": {
            "input_audio": "~/captures/input.wav",
            "train_destination": "~/captures/models",
            "modeled_by": "Your Name",
            "reamp_send_level": null,
            "reamp_return_level": null,
            "silent_run": true,
            "save_esr_plot": true,
            "epochs": 20,
            "reamp_latency": null,
            "threshold_esr": 0.01
        }
    }

Use an existing NAM input WAV and an existing destination folder. Paths can
be absolute, start with ``~``, or be relative to the settings file. Reamp
levels are measured in dBu. Reamp latency is a signed integer in samples, or
``null`` for automatic calibration. Use a positive integer for epochs and a
non-negative number for Threshold ESR, or ``null`` to leave the threshold off.
Missing or invalid values use the trainer's usual defaults.

Restart the trainer to load changes. Select the reamped Output Audio for
your capture as usual. Open "Metadata..." and click "Ok" to
apply the prefilled metadata to a training run. Edits made in the trainer apply
in the current session. Edit the JSON file to change startup defaults.
