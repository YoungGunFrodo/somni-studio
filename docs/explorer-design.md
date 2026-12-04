# Somni the explorer: senses that seek, everywhere at once (2026-12-03)

The user: "if somni is hypothetically a person in a computer, its thought process should be: oh look, is that a
device on the network or plugged into my PC? let's see what it is. can I connect to it? can I get data from it? oh
it's a camera, I can use this to see and hear, let's add it. if I can see it but not add it, I will ask my user if
they can help, or if I am allowed to log this as a background task to troubleshoot." And: one camera and one
microphone at a time is not enough. The user walks between rooms, someone else asks something in another room, and
the user asks what is happening in a room they are not in.

## What exists (2026-12-03)

- `mind/scout.py`: the PC's own cameras and microphones, by hardware id, adopted when they work, losses told. One
  camera and one microphone in use at a time.
- Home Assistant: every entity is a sense of its kind on the next read, and changes are pushed (`ha_events.py`).
  Its discovered-but-not-added devices are listed on request (`home_discovered`), and adding them waits for the user.
- `devices_find`: network devices (cast, etc.) when asked.

## The explorer loop (a drive of the mind, not a timer of code)

1. **Notice.** Sources run continuously and cheaply: USB/PnP arrivals, DirectShow devices, mDNS/SSDP/cast
   announcements on the home network, Home Assistant's discovery flows, new HA entities. Each new thing is a
   journal happening: "a new device appeared: <what the source says>".
2. **Wonder.** The mind's curiosity drive (`drives.py`) makes an unknown device a goal: what is it?
3. **Look.** Identify it read-only, by protocol and manufacturer (a USB class, a DLNA/ONVIF description, a cast name).
4. **Try.** Connect read-only: a frame from a camera, a second of sound from a microphone, a state from a sensor, the
   status of a speaker. Nothing is changed, no password is guessed.
5. **Adopt.** What gives data becomes a sense, with its room (from Home Assistant's area, or asked). Somni says it
   ("I can see the living room now"). A device that controls something (a plug, a lock) is never adopted for control
   without the user's yes.
6. **Ask or work on it.** Seen but not usable (needs a login, a pairing button, a driver, an integration): Somni asks
   the user for help, or offers a background task to troubleshoot (the teacher can write the integration code as a
   tool). Each step is in the journal.

Never: guessing or brute-forcing passwords, scanning outside the home network, adopting someone else's device
(a neighbour's TV on shared Wi-Fi is "seen, not mine" until the user says otherwise).

## Many senses at once, by room

- **Every camera and microphone is its own sense with a room.** The cheap tier runs on all of them all the time
  (motion, brightness, the kind of sound); the expensive tier (faces, the scene model, speech recognition) runs where
  something is happening, within a budget.
- **Where people are** is fused from all of them (cameras, microphones, phones, motion sensors): "the user is in the
  kitchen".
- **A question is answered where it was asked.** Each microphone listens for its wake word; the answer is spoken on
  that room's speaker.
- **"What is happening in the garage?"** looks through the garage's camera and reads the garage's senses
  (`camera_look` and `home_states` take a room).
- **Satellites.** A Raspberry Pi (or a Home Assistant Voice / ESPHome device) per room is a microphone, camera and
  speaker that streams to the PC's brain over the Wyoming protocol, as Home Assistant's own voice satellites do; the
  brain stays on the PC (a 4B model on a Pi would answer in 10-20 s, and nights need the GPU).

## Order of work

1. Core tools and a tool library (files, running code, tools written once and kept), so new integrations can be
   written and kept as tools instead of hand-built in Studio.
2. The explorer loop for what is easy to reach first: PC devices (scout, extended to many at once), Home Assistant
   (new entities and discovery flows), cast/DLNA speakers and displays.
3. Senses by room, and answers spoken where they were asked.
4. Satellites.
