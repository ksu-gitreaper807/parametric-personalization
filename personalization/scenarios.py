"""Authored scenario catalog. Option order in the dataset is assigned separately."""

from dataclasses import dataclass


PRIORITIES = ("mechanisms", "delivery", "measurement")
RATIONALES = {
    "mechanisms": "It provides a chance to build from scratch and explain how the mechanism works.",
    "delivery": "It prioritizes a usable deliverable and an established path to shipping it.",
    "measurement": "It emphasizes controlled comparisons, measurable performance, and trade-offs.",
}


@dataclass(frozen=True)
class Scenario:
    key: str
    domain: str
    prompt: str
    options: tuple[str, ...]
    priorities: tuple[str, ...] = PRIORITIES


TRAIN = (
    Scenario("garden", "irrigation", "Pick a weekend irrigation project.", (
        "Build a gravity-feed manifold from fittings and trace pressure changes through it.",
        "Fit a supported irrigation kit with a weatherproof controller.",
        "Measure the water delivery variance of different drip heads under matched conditions.",
    )),
    Scenario("sound", "audio", "Choose a first recording workshop.", (
        "Build a basic microphone preamp and trace the signal through each stage.",
        "Use a supported template to record and publish a voice sample.",
        "Compare background noise and clipping across several gain settings.",
    )),
    Scenario("bread", "baking", "Pick a bread-making exercise.", (
        "Make a starter from flour and water and study the stages of fermentation.",
        "Follow a bakery's repeatable recipe to deliver loaves for an event.",
        "Run a trial varying hydration and measure changes in crumb and rise.",
    )),
    Scenario("camera", "photography", "Choose a photography weekend.", (
        "Assemble a pinhole camera and work out how the aperture affects the image.",
        "Use a familiar camera setup to finish a small commissioned portrait set.",
        "Measure depth of field and sharpness under controlled lighting.",
    )),
    Scenario("wind", "energy", "Pick a small wind-power project.", (
        "Build a wind turbine from sheet material and explain the blade geometry.",
        "Install a proven battery-charging kit and deliver a working demonstration.",
        "Compare the power curves of ready-made turbines at matched wind speeds.",
    )),
    Scenario("color", "printing", "Choose an activity for a printmaking workshop.", (
        "Build a handheld press and inspect how its linkages distribute pressure.",
        "Use a reliable press and template to finish a run of posters.",
        "Compare ink coverage and edge sharpness across papers while holding pressure fixed.",
    )),
    Scenario("music", "instruments", "Pick an instrument project.", (
        "Construct a string instrument and reason about how the bridge transmits vibration.",
        "Assemble a proven instrument kit and prepare it for a performance.",
        "Measure how tuning stability varies with string materials during repeated practice.",
    )),
    Scenario("model", "transport", "Pick a model railway activity.", (
        "Build a working switch linkage and trace how each part moves.",
        "Finish an exhibition layout using preassembled track and standard controls.",
        "Compare stopping distances across locomotives under repeated runs.",
    )),
    Scenario("lighting", "lighting", "Choose a workshop on lighting.", (
        "Wire a basic dimmer and trace how its circuit shapes the output.",
        "Set up an off-the-shelf lighting scene for a live event.",
        "Measure brightness and flicker across commercial lamps.",
    )),
)

VALIDATION = (
    Scenario("mapping", "cartography", "Choose a mapping exercise.", (
        "Implement a map projection and derive how it transforms coordinates.",
        "Publish a reliable visitor map using an established mapping platform.",
        "Compare positional errors across map projections against surveyed points.",
    )),
    Scenario("glass", "optics", "Pick a hands-on optics project.", (
        "Assemble lenses and derive why the arrangement magnifies the image.",
        "Assemble a proven kit that can be used at an outreach event.",
        "Measure and compare distortion across existing lens assemblies.",
    )),
    Scenario("wood", "joinery", "Choose a joinery project.", (
        "Cut a set of joints and explain how their geometry distributes a load.",
        "Use a documented joint system to finish shelves for a reading room.",
        "Test commercial connectors and report their failure loads and repeatability.",
    )),
)

TEST = (
    Scenario("project-choice", "systems", "Predict which previously unseen project this person would prefer.", (
        "CPU cache simulator covering direct-mapped, set-associative, and fully associative caches. Implement the lookup and replacement mechanisms from scratch and explain the hardware behavior.",
        "Production REST API platform with authentication, data storage, deployment, and operational monitoring.",
        "GPU matrix multiplication with memory coalescing, tiling, shared memory, and occupancy analysis. Build kernels from scratch and benchmark the performance trade-offs.",
    )),
    Scenario("forecast", "meteorology", "Choose between two weather projects.", (
        "Implement a simple atmospheric model and derive the assumptions it makes.",
        "Compare precipitation forecast error across several public data products.",
    ), ("mechanisms", "measurement")),
    Scenario("museum", "museum-design", "Choose between two exhibit projects.", (
        "Deliver an accessible exhibit with a reliable existing exhibit controller.",
        "Compare visitor completion times and error rates across existing interfaces.",
    ), ("delivery", "measurement")),
    Scenario("water", "hydrology", "Choose a project for a watershed workshop.", (
        "Build a physical watershed model and explain why changes to its channels affect overflow.",
        "Set up a proven flood-alert display for a community center.",
        "Compare prediction errors of existing flood models across controlled rainfall traces.",
    )),
    Scenario("textile", "weaving", "Choose a weaving project.", (
        "Assemble a small loom and trace the relation between its motion and the weave.",
        "Use a familiar loom pattern to finish a commissioned textile.",
        "Compare tensile strength across commercially woven samples.",
    )),
    Scenario("battery", "energy-storage", "Choose a project on battery storage.", (
        "Build a safe software simulation of battery degradation and explain how each term affects its output.",
        "Configure an established battery inventory tool so a repair shop can deploy it.",
        "Benchmark the error of public state-of-charge models against fixed traces.",
    )),
)
