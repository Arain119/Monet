"""Curated watercolor painting prompts for training and fixed evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path

TRAIN_PROMPTS: list[str] = [
    # Botanicals & Flowers (core Surya domain)
    "A peach hibiscus flower in loose botanical watercolor with soft coral petals and deep crimson center",
    "A cluster of blue hydrangeas in wet-on-wet watercolor on warm cotton paper",
    "A single white magnolia blossom on a dark gnarled branch in delicate watercolor",
    "Red poppies swaying in a summer breeze, airy watercolor washes and fine ink stems",
    "A blooming pink peony with layered translucent petals and fresh sage leaves",
    "Golden sunflowers leaning toward sunlight, warm ochre washes and textured charcoal seeds",
    "Purple iris flowers in luminous watercolor with delicate veining and negative-space highlights",
    "A sprig of lavender tied with twine, loose violet bleeds and feathery foliage",
    "Water lilies floating on a calm pond, Monet-inspired reflections in cerulean and rose",
    "Japanese cherry blossoms on an arching bough against a pale misty wash",
    "A potted monstera plant beside a sunlit window in fresh botanical watercolor",
    "Wild daisies and buttercups in a glass mason jar with soft refracted shadows",
    "An orange bird of paradise flower with dramatic angular petals in vibrant watercolor",
    "A single red camellia resting on pale linen with soft wet-edge shadows",
    "Eucalyptus branches in muted silver-green watercolor washes",
    "Yellow daffodils emerging from damp earth in crisp spring watercolor",
    "A trailing wisteria vine cascading in soft lavender and indigo",
    "A delicate lotus flower rising above dark teal pond water",
    "Autumn maple leaves scattered across warm paper in burnt sienna and vermilion",
    "A botanical study of figs cut in half showing ruby interiors and green leaves",
    # Fruits & Still Life
    "Three ripe lemons on a ceramic plate with ultramarine shadows in loose watercolor",
    "A sliced pomegranate spilling ruby seeds on warm watercolor paper",
    "A rustic ceramic teapot beside a teacup with rising steam in quiet watercolor",
    "Freshly baked sourdough loaf and a wooden bread knife on a linen cloth",
    "A glass bottle of olive oil, rosemary sprigs, and ripe tomatoes in Mediterranean watercolor",
    "Two Bartlett pears glowing in afternoon light with soft chartreuse and russet washes",
    "A bowl of ripe cherries with glossy highlights left as bare white paper",
    "An open sketchbook, brass fountain pen, and watercolor palette on a wooden desk",
    "A terracotta vase holding dried pampas grass against a sunlit plaster wall",
    "A stack of vintage hardcover books with a reading lamp casting warm amber glow",
    "Freshly picked strawberries in a woven basket in lively watercolor",
    "A copper kettle reflecting warm kitchen light in expressive watercolor washes",
    "An espresso cup and a flaky croissant on a Parisian cafe marble table",
    "A cluster of purple grapes on the vine with misty bloom and crisp leaf shadows",
    "A glass carafe of red wine and two figs in moody chiaroscuro watercolor",
    # Landscapes & Seascapes
    "Misty pine mountains at dawn with layered indigo washes and pale golden sky",
    "A quiet Venetian canal at sunset with shimmering terracotta reflections",
    "Rolling Tuscan hills lined with cypress trees under warm ochre afternoon light",
    "A lone red lighthouse on rocky cliffs above foamy Prussian blue waves",
    "An impressionist haystack in a golden meadow at dusk, inspired by Monet",
    "A wooden rowboat moored by reeds on a still foggy lake at sunrise",
    "Snowy birch forest in winter twilight with cobalt shadows across white snow",
    "A coastal fishing village with pastel houses cascading down to a turquoise harbor",
    "A stone footbridge arching over a mossy woodland stream in soft greens",
    "Dramatic storm clouds gathering over an open wheat field in expressive wet washes",
    "Terraced rice paddies reflecting a rose-gold evening sky in delicate watercolor",
    "A desert canyon at golden hour with layered sienna, violet, and ochre cliffs",
    "Sailboats drifting across a calm Mediterranean bay in pale cerulean and sunlit white",
    "An old stone windmill on a windy moor under sweeping watercolor clouds",
    "A tranquil bamboo grove veiled in morning mist with minimal sumi-like washes",
    "Autumn reflections of golden aspens along a quiet mountain river",
    "A narrow cobblestone alleyway in Kyoto after rain with glowing warm lanterns",
    "Waves crashing against dark basalt sea stacks in dynamic splattered watercolor",
    "A sunlit lavender field in Provence stretching toward distant violet hills",
    "A lone oak tree standing on a grassy knoll under a luminous apricot sunset",
    # Animals & Birds
    "A kingfisher perched on a reed in brilliant turquoise and burnt orange watercolor",
    "Two koi fish swimming in a circular eddy of pale indigo and vermilion washes",
    "A red fox curled up in autumn leaves, expressive fur texture in loose watercolor",
    "A barn owl gliding silently across a pale moonlit sky",
    "A hummingbird hovering beside a scarlet trumpet flower, airy motion washes",
    "A sleeping ginger tabby cat bathed in warm window sunlight",
    "A great blue heron standing motionless in shallow marsh water with rippled reflection",
    "A flock of swallows banking across a pale peach evening sky",
    "A sea turtle gliding through translucent aquamarine water with dappled light",
    "A Robin perched on a frost-dusted holly branch in crisp winter watercolor",
    "A graceful white swan drifting across dark emerald pond water",
    "A monarch butterfly resting on a wildflower in luminous orange and ink-black",
    # Architecture & Urban Sketches
    "A rain-slicked Paris street at dusk with glowing streetlamps and blurred umbrellas",
    "A sunlit Mediterranean doorway framed by magenta bougainvillea",
    "The silhouette of a gothic cathedral rising through morning fog in muted lavender",
    "A traditional wooden boathouse reflected in calm fjord water",
    "A cozy greenhouse filled with lush ferns and terracotta pots",
    "A sunlit Italian piazza with arched colonnades and long afternoon shadows",
    "A vintage tram turning a corner in Lisbon in loose urban-sketch watercolor",
    "A quiet country cottage with a thatched roof and blooming garden path",
]

EVAL_PROMPTS: list[str] = [
    "A peach hibiscus flower in watercolour with layered translucent petals and soft green leaves",
    "Water lilies floating on a tranquil pond with Monet-inspired blue and rose reflections",
    "Three ripe lemons and a sprig of rosemary on a ceramic plate with cool blue shadows",
    "Misty mountain ridges at sunrise in layered indigo and pale gold watercolor",
    "A turquoise and orange kingfisher perched on a slender reed above still water",
    "A sunlit Mediterranean blue doorway framed by cascading bougainvillea",
    "Two koi fish circling in clear pond water with delicate vermilion and ink washes",
    "A quiet wooden rowboat moored on a foggy lake at dawn",
    "A glass jar of wildflowers with soft refracted light on warm cotton paper",
    "A lone red lighthouse on rocky cliffs above windswept ocean waves",
    "Red poppies in a breezy meadow with airy watercolor washes and fine ink stems",
    "A rain-washed cobblestone street at dusk with glowing warm amber lanterns",
]


class PromptDataset:
    """Provides reproducible training batches and fixed evaluation prompts."""

    def __init__(
        self,
        train_prompts: list[str] | None = None,
        eval_prompts: list[str] | None = None,
        extra_jsonl: Path | None = None,
        seed: int = 42,
    ) -> None:
        self.train_prompts = list(train_prompts or TRAIN_PROMPTS)
        self.eval_prompts = list(eval_prompts or EVAL_PROMPTS)
        if extra_jsonl and extra_jsonl.exists():
            for line in extra_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                prompt_text = obj if isinstance(obj, str) else obj.get("prompt", "")
                if prompt_text:
                    self.train_prompts.append(prompt_text)
        self._rng = random.Random(seed)
        self._cursor = 0
        self._order = list(range(len(self.train_prompts)))
        self._rng.shuffle(self._order)

    def sample_batch(self, batch_size: int) -> list[str]:
        batch: list[str] = []
        for _ in range(batch_size):
            if self._cursor >= len(self._order):
                self._rng.shuffle(self._order)
                self._cursor = 0
            batch.append(self.train_prompts[self._order[self._cursor]])
            self._cursor += 1
        return batch
