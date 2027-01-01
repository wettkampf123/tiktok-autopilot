"""Szenen, Farbwelten und Texte der ruhigen Videos ohne Sprache. Texte auf Englisch, weil das Publikum international ist."""

# h0/span: Farbkreis in Grad, L/C: Helligkeit und Sättigung, dl: Helligkeitsverlauf, boden: lineares RGB
FARBEN = {
    "regenbogen": dict(h0=8, span=-285, boden=(.011, .014, .028), metall=(1., .74, .36)),
    "sonnenuntergang": dict(h0=92, span=-125, dl=-.10, boden=(.024, .011, .026), metall=(1., .62, .48)),
    "ozean": dict(h0=165, span=125, dl=-.14, boden=(.006, .019, .028), metall=(.86, .89, .95)),
    "beeren": dict(h0=290, span=105, boden=(.026, .010, .018), metall=(1., .62, .48)),
    "wald": dict(h0=112, span=88, dl=-.10, boden=(.008, .019, .013), metall=(1., .74, .36)),
    "bonbon": dict(h0=0, span=-300, L=.10, C=.65, boden=(.022, .017, .032), metall=(.86, .89, .95)),
    "feuer": dict(h0=18, span=82, dl=.14, boden=(.017, .013, .012), metall=(1., .74, .36)),
    "polarlicht": dict(h0=145, span=195, boden=(.007, .012, .023), metall=(.86, .89, .95)),
}

SZENEN = {
    "domino": dict(titel="dominoes", tags="#domino #dominoes",
                   zeilen=["One push. {n} dominoes. 🔊", "{n} dominoes, one tiny push. Wait for the gold ball 🟡", "Sound on for the last one 🔔",
                           "Watch the colors appear, one by one 🎨", "{n} in a row. Would you dare to push the first one?",
                           "The sound of {n} falling dominoes 🎧"]),
    "murmeln": dict(titel="marbles", tags="#marbles #marblerun",
                    zeilen=["{n} glass marbles. Every color finds its place ✨", "Which color will stack the highest? 👀", "Sound on. {n} marbles, pure calm 🎧",
                            "From chaos to order in 13 seconds", "Pick a color before they land 👇", "Marble rain 🌧️ headphones on"]),
    "pendel": dict(titel="pendulum wave", tags="#pendulum #physics",
                   zeilen=["They drift apart. Then watch what happens ✨", "{n} pendulums, one perfect loop ♾️", "How many loops did you watch? ♾️",
                           "Chaos, then perfect sync 🎶", "Breathe in. Breathe out. 🎧", "{n} pendulums that always find each other again"]),
}
