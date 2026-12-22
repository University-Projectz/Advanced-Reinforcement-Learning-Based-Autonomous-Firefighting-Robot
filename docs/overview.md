# Overview

This page tells the story of the project: the problem we saw, the idea we had, and the road we have taken so far.

## The problem

Somewhere in a building, a fire starts. It is small, and nobody has seen it.

A minute later there is smoke in the corridor. Then the lights are gone, the rooms disappear,
and a door that was open is now blocked. Outside, people are asking the same question: *where is the fire?*

There is only one way to find out. **Someone has to walk in.**

Firefighters do this every day. They enter the place everyone else is running from,
without knowing what is behind the next door.

## Our idea

We kept coming back to one question: **what if the first one through that door was not a person?**

Imagine a robot that is already there. It waits quietly in a corner of a building, or on a street,
for a day everyone hopes will never come. When that day comes, it does not wait for a call.
It moves, it searches, it finds the fire, and it fights it while it is still small.

If it fails, we lose a machine. **Not a life.**

## Version 1: the first robot

It began with a small car, a few wires and sensors that could feel a flame. No simulation, no learning.
Just a machine, and three students from the **Egyptian Chinese University (ECU)** who believed in it.

### The night before

The night before the competition, we did not go home.

We stayed at the university, the three of us and the robot. The place that had been our classroom
became our workshop, and for one night, our home. There was always one more thing to check,
and one more test to run.

When morning came, we had not slept much. But we were ready.

### The championship

**21 February 2025.** The **Robotics Championship Egypt**, the first edition ever held in the country.

We walked in with a small car in our hands and the name of our university behind us,
and entered the **Free Style (Adult)** category.

Then they called our name. **We won third place.**

<figure markdown="span">
  ![Our team on stage with the third place trophy](assets/images/award_ceremony_third_place_2025.jpg){ width="700" }
  <figcaption>Third place, Free Style (Adult). Photo: Robotics Championship Egypt, 2025</figcaption>
</figure>

We had come with a small car and one night with almost no sleep.
We went home as the **third best team in all of Egypt**.

And with it came something we had not dared to expect: we had **qualified to represent Egypt**,
and the Egyptian Chinese University, at the **international finals in Romania**.

<figure markdown="span">
  ![Our official qualification letter](assets/images/qualification_letter_2025.jpg){ width="560" }
  <figcaption>Our official qualification letter. Private details have been removed.</figcaption>
</figure>

### After the lights

Later that night, outside the hall, we took one more photo. No stage, no screen.
Just the three of us, the trophy, and the feeling that all of it had been worth it.

<figure markdown="span">
  ![The three of us with the trophy](assets/images/team_with_trophy_2025.jpg){ width="440" }
</figure>

Version 1 was built by a team of three, each one essential to it:

**[Amr Alaa](https://www.linkedin.com/in/amr-abass-550532416/)** ·
**[Mina Wagih](https://www.linkedin.com/in/minawagihz/)** ·
**[Youssef Hassan](https://www.linkedin.com/in/youssef-hassan-834201305/)**

## Why reinforcement learning

The first robot followed fixed instructions. That was enough for a competition, but not for a real fire.
How do you prepare a robot for something that never happens the same way twice?

You cannot write down every fire. So I stopped giving the robot instructions, and let it **learn**.

At first it knew nothing. It hit walls, wasted its water and ran out of battery, again and again.
Every mistake cost it a little, every fire it put out was rewarded, and slowly it began to find its way.

All of this happened in a simulation, where a robot can fail a thousand times and nobody gets hurt.

## Version 2: a robot that learns

Version 2 is the same idea, with a robot that learns by itself.

It starts with the place where the robot practices. I built a simulation of a burning building: four rooms, smoke, people moving around,
and a robot with limited water and battery. The robot trains there until it can find the fires,
put them out and return to its station.

![The robot in the burning building](assets/images/gui_3d.png)

In the normal building, it completes the mission in **99% of the tests**.

### Back to the real car

This project does not stop at the screen. **It runs on real hardware**: a small car with an Arduino,
four motors and three flame sensors, looking left, ahead and right. The car cannot see the room.
It only feels how strong the flame is on each side, and it has to decide where to go.

Training it on the floor would take too long, so I built a second simulation, made just for the car.
There it practices thousands of times with weak flames, strong flames, noisy sensors and slipping wheels,
because the real world is never exact.

<figure markdown="span">
  ![The car learning to find the flame](assets/images/car_gui.png){ width="700" }
  <figcaption>The car's training program: it searches for the flame in its own simulation</figcaption>
</figure>

In that simulation, it finds the flame in **85% of the tests**, against 69% for a car that follows fixed rules.
What it learned is then loaded onto the Arduino, so the real car starts with that experience
and can keep learning on its own.

## What comes next

**Every building has a fire extinguisher. One day, it will have a robot.**

Fire protection today can detect a fire and call for help. What it does not do is go and find the fire.
Between the alarm and the arrival of the firefighters, the building is on its own,
and those are the minutes that decide everything.

**That gap is what we are building for.**

Our goal is an autonomous robot that lives where the risk is. Always charged, always ready,
and on its way the moment something goes wrong. A robot that works where people should not have to:
in smoke, in heat, in the dark.

### Why we believe in it

- **It started in the real world.** Our first robot placed third in all of Egypt.
- **It learns.** We do not want to write a new program for every building. We want a robot that practices,
  and in simulation, practice is fast and safe.
- **It grows.** In simulation, two robots working together finish the mission in almost half the steps.
  One robot can protect a floor. A team can protect a whole site.

### Where we are now

We are in **research and development**, making the robot stronger and more reliable,
while we **study the market** to find where it is needed first.

The road ahead has three steps:

1. **A stronger robot.** Better in heavy smoke, and ready for bigger buildings.
2. **A real trial.** The robot working in a real space, in controlled tests.
3. **A first partner.** A place that needs it, and wants to build it with us.

From a small car, to a robot that learns, to a product that saves lives.
**Two of those steps are behind us. We are working on the third.**

## The people behind it

We did not get here alone. These are the people who helped us.

<div class="people" markdown>

<div class="person" markdown>
<div class="person-id"><strong>Dr. Sameh Zarif</strong><span>Vice Dean, Faculty of Computers and Information Systems<br>Associate Professor</span></div>

<div class="person-text" markdown>
Without him, we would not have made this project. He supported us, and he was the one who encouraged us
to use reinforcement learning and to keep working on the project. He taught us, and he helped us develop it
until it reached this stage.

**Thank you, Doctor.**
</div>

</div>

<div class="person" markdown>
<div class="person-id"><strong>Dr. Noha Mohamed</strong><span>Associate Professor</span></div>

<div class="person-text" markdown>
Before there was a robot, there was Dr. Noha. She introduced us to this field, and she was the one who told us
about the Robotics Championship in 2025. She helped us and guided us through the competition.

Everything on this page started with a door she opened. **Thank you, Doctor.**
</div>

</div>

<div class="person" markdown>
<div class="person-id"><strong>Eng. Shams Ashraf</strong><span>Teaching Assistant</span></div>

<div class="person-text" markdown>
She is a big part of the reason this project exists. She taught us, and she always pushed us to develop it further.
Every time we thought it was finished, she encouraged us to make it better.

**Thank you, Eng. Shams.**
</div>

</div>

</div>
