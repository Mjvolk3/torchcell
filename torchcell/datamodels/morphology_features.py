# torchcell/datamodels/morphology_features.py
# [[torchcell.datamodels.morphology-features]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datamodels/morphology_features.py
# Test file: tests/torchcell/datamodels/test_morphology_features.py
"""Feature vocabularies for cell-morphology assays, one entry per assay.

The registry ``MorphologyPhenotype.assay`` names. It holds one bacterial assay today
(Campos 2018) and nothing in it is host specific, which is why neither the module nor
the class it serves carries a host prefix since the ontology unification of 2026-10-15.

``CalMorphPhenotype`` carries its vocabulary as two module-level frozensets of the 281
base and 220 CV parameters a yeast imaging program emits
(:mod:`torchcell.datamodels.calmorph_labels`), and its two validators reject anything
outside them. That shape is right and that vocabulary is not transferable: CalMorph is a
*S. cerevisiae* image-analysis program, so a bacterial screen's own symbols are not
CalMorph parameters and storing them under CalMorph keys would assert a measurement
nobody made.

This module keeps the shape and moves the vocabulary one level out: the permitted label
set is a property of the ASSAY, declared here as a typed :class:`MorphologyAssay`, and
``MorphologyPhenotype.assay`` names which assay a record was measured by. A
later bacterial imaging screen adds an assay here; it does not widen anyone else's label
set, and a record measured by one assay can never be read under another's vocabulary.

Each :class:`MorphologyFeature` carries four things the source states and nothing it does
not: the key a record uses, the source's own name for the feature, WHAT STATISTIC the
number is, and its unit as the source writes it (``None`` when the source writes none).
The statistic is not decoration. Campos 2018's 26 morphology symbols are six different
statistics (a mean over cells, a coefficient of variation over them, a Pearson
correlation across them, a regression intercept fitted to them, a population fraction,
and a cell age inferred from such a fraction), and averaging a correlation with a
relative timing is meaningless.

VOCABULARY SOURCE, and why it is Appendix Table S1 rather than the main text. Campos's
main text counts "19 morphological features", while Appendix Table S1 ("Features
considered in this study and their associated symbols") names 21 morphological symbols,
the difference being the mean and variability of nucleoid area, which the text leaves out
of its headline count and Fig 8A treats as its own category. Table S1 is the release's
naming authority (the main text points at it: "The name and abbreviation for all the
features can be found in Appendix Table S1"), it names every released feature column, and
it is what the loader's keys are checked against. Table S1 also lists two GROWTH symbols,
``alpha_max`` and ``ODmax``, which are plate-reader population measurements rather than
morphology and are therefore not in this vocabulary (``alpha_max`` is served as the
``FitnessPhenotype`` of ``GrowthRateCampos2018Dataset``; ``ODmax`` has no phenotype class,
recorded as a separate gap). So Table S1's 28 symbols are 26 morphology plus 2 growth,
and the 26 here are exactly the morphology ones.

KEY SPELLING. The key is the Dataset EV2 column symbol, not Table S1's typeset symbol.
Table S1 writes the coefficients of variation with a subscript (``CV`` plus a subscripted
``L``) and the rho with a Symbol-font glyph, so reading the ``.docx`` text flattens them
to ``CVL`` and ``r CD``; the released data columns write the same features as ``CV_L`` and
``rho_CD``. The machine-readable form is the one a loader and a stored record can round
trip, so it is the key, and Table S1's own text is kept verbatim in
:attr:`MorphologyFeature.name`.

UNIT SOURCE. Appendix Table S1 has no unit column and ``paper.md`` states no feature
unit anywhere. The units come from the release itself: Dataset EV2's ``Legend normalized
data`` sheet names each feature with its unit (``Mean cell length (µm)``), and the
``Normalized data`` header row carries the same parenthetical (``<L> (µm)``). Eight of the
26 have a unit there and the other 18 have none, which is the honest record: a coefficient
of variation, a correlation, a shape factor, a relative timing and a population fraction
are all dimensionless, and nothing is invented for them.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MorphologyFeatureGroup(StrEnum):
    """The group a feature belongs to, as its source's own feature table groups them.

    Campos 2018's Appendix Table S1 carries three group headings, "Morphological
    features", "Growth features" and "Cell cycle features". The growth features are
    plate-reader population measurements and are not morphology, so only the other two
    are groups a morphology assay can declare.

    - ``morphological``: a cell-shape or nucleoid-size feature of the imaged cells.
    - ``cell_cycle``: a cell-cycle feature derived from the same images (a constriction
      correlation, a nucleoid-constriction intercept, an inferred relative timing, or the
      fraction of cells in a nucleoid state).
    - ``subcellular_structure``: the presence of a cytologically scored structure inside
      the imaged cells, read through a fluorescent marker rather than from the cell's
      outline (Kofoed 2015 Table S5: the share of cells with Lsm1-GFP foci, which the
      paper calls P-bodies). The source's table has one feature and no group heading,
      so the group is named for what the feature is.
    - ``cell_confidence``: a quality measure of one segmented object, or a probability
      derived from such measures, that the object is a properly identified cell.
    - ``protein_expression``: a measurement of a fluorescently tagged protein inside one
      segmented object: its intensity, or the spatial spread of that intensity.
    """

    morphological = "morphological"
    cell_cycle = "cell_cycle"
    subcellular_structure = "subcellular_structure"
    # Handfield 2013 has no feature table, so its per-object columns are grouped by the
    # Methods section that defines them: "Cell shape" is ``morphological``, and the two
    # below are "Cell confidence" and "Protein expression measurements".
    cell_confidence = "cell_confidence"
    protein_expression = "protein_expression"


class MorphologyStatistic(StrEnum):
    """What one released morphology number IS, so two of them are never pooled.

    A per-strain morphology profile is not a vector of like quantities. Campos 2018
    releases a mean, a coefficient of variation, a Pearson correlation, a fitted
    intercept, an inferred cell age and a population fraction side by side in one row,
    and only the mean/CV pair shares a scale. Naming the statistic is what lets a
    consumer refuse to average across them.

    - ``mean``: the arithmetic mean of a per-cell quantity over the strain's cells.
    - ``median``: the median of a per-cell quantity over the strain's cells. A robust
      location distinct from ``mean``: Silvis 2021 reports a median cell length and
      width ("calculating the median cell length and width"), not an arithmetic mean,
      and filing a median under ``mean`` would misstate which location statistic the
      number is. It shares the ``morphology`` dict with ``mean`` (both are locations,
      not CVs), and the assay says which one each symbol is.
    - ``coefficient_of_variation``: the standard deviation of that per-cell quantity
      divided by its mean, over the same cells. Non-negative by construction.
    - ``pearson_correlation``: a Pearson correlation coefficient between two per-cell
      quantities, computed across the strain's cells. Bounded in [-1, 1].
    - ``regression_intercept``: the intercept of a line fitted to the strain's
      single-cell data, the slope being set by a correlation coefficient.
    - ``fraction_of_cells``: the proportion of the strain's scored cells in a state.
      Bounded in [0, 1] up to the source's own bias correction.
    - ``inferred_relative_timing``: a population-level cell age at which a cell-cycle
      event occurs, inferred from such a fraction under a steady-state assumption, in
      relative cell-cycle units rather than any clock unit.
    - ``per_object_value``: a quantity computed on ONE segmented object (one cell, or
      one object the source's image analysis classed otherwise) and released per
      object, so it is not a statistic over a strain's cells. The feature's own name
      says what is computed inside the object (a coordinate, an area, a pixel mean,
      standard deviation, skewness or kurtosis, a distance, a probability).
    """

    mean = "mean"
    median = "median"
    coefficient_of_variation = "coefficient_of_variation"
    pearson_correlation = "pearson_correlation"
    regression_intercept = "regression_intercept"
    fraction_of_cells = "fraction_of_cells"
    inferred_relative_timing = "inferred_relative_timing"
    per_object_value = "per_object_value"


class MorphologyFeature(BaseModel):
    """One named feature of a bacterial cell-morphology assay.

    ``symbol`` is the dictionary key a stored record uses, so it is the release's own
    machine-readable column symbol. ``name`` and ``unit`` are the source's own words,
    verbatim; ``unit`` is ``None`` when the source writes none, never a guess.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(
        description="the record's dictionary key: the release's own column symbol"
    )
    name: str = Field(description="the source's own name for the feature, verbatim")
    group: MorphologyFeatureGroup
    statistic: MorphologyStatistic
    unit: str | None = Field(
        default=None,
        description="the unit as the source writes it; None when the source writes none",
    )
    note: str | None = Field(
        default=None,
        description="what the source states about this feature beyond its name: the "
        "subset of cells it is computed over, a definition, or a conflict in the "
        "release's own legends",
    )

    @field_validator("symbol", "name")
    @classmethod
    def non_empty(cls, value: str) -> str:
        """A feature with no symbol or no name cannot be checked against a source."""
        if not value:
            raise ValueError("a morphology feature needs a symbol and a name")
        return value


class MorphologyAssay(BaseModel):
    """The feature vocabulary of one bacterial cell-morphology assay.

    This is the object ``MorphologyPhenotype`` validates against: the permitted
    label set is a property of the assay, so adding an assay cannot widen another one's
    vocabulary.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(description="the assay key a phenotype record names")
    description: str = Field(
        description="what was imaged, with what software, and where the vocabulary "
        "comes from"
    )
    features: tuple[MorphologyFeature, ...]
    object_classes: dict[str, str] = Field(
        default_factory=dict,
        description="for an assay released per segmented object: the classes the "
        "source's image analysis assigns to an object, keyed by the release's own "
        "symbol, each with the source's meaning. Empty for an assay released per "
        "strain, whose records name no object class",
    )

    @model_validator(mode="after")
    def validate_features(self) -> MorphologyAssay:
        """An assay needs features, and its symbols must be distinct."""
        if not self.features:
            raise ValueError(f"morphology assay {self.name!r} declares no features")
        symbols = [feature.symbol for feature in self.features]
        duplicates = sorted({s for s in symbols if symbols.count(s) > 1})
        if duplicates:
            raise ValueError(
                f"morphology assay {self.name!r} repeats symbols {duplicates}"
            )
        return self

    @property
    def by_symbol(self) -> dict[str, MorphologyFeature]:
        """Every feature of this assay, keyed by the symbol a record uses."""
        return {feature.symbol: feature for feature in self.features}

    @property
    def value_symbols(self) -> frozenset[str]:
        """Symbols belonging in ``morphology``: every statistic but the CVs."""
        return frozenset(
            feature.symbol
            for feature in self.features
            if feature.statistic is not MorphologyStatistic.coefficient_of_variation
        )

    @property
    def coefficient_of_variation_symbols(self) -> frozenset[str]:
        """Symbols belonging in ``morphology_coefficient_of_variation``."""
        return frozenset(
            feature.symbol
            for feature in self.features
            if feature.statistic is MorphologyStatistic.coefficient_of_variation
        )

    def symbols_of_group(self, group: MorphologyFeatureGroup) -> frozenset[str]:
        """The symbols this assay assigns to one group."""
        return frozenset(
            feature.symbol for feature in self.features if feature.group is group
        )


# --------------------------------------------------------------------------- #
# Campos 2018: the imaged Keio collection
# --------------------------------------------------------------------------- #
_MORPH = MorphologyFeatureGroup.morphological
_CYCLE = MorphologyFeatureGroup.cell_cycle
_MEAN = MorphologyStatistic.mean
_CV = MorphologyStatistic.coefficient_of_variation

#: Every coefficient of variation of the Campos assay is this statistic, stated once:
#: "We also measured the variability of these features by calculating their coefficient
#: of variation (CV, the standard deviation divided by the mean)."
_CV_NOTE = (
    "the standard deviation of the per-cell quantity divided by its mean, over the "
    "strain's imaged cells"
)

#: The 26 morphology symbols of Appendix Table S1, in Table S1's own order. The two
#: growth symbols Table S1 also lists, ``alpha_max`` ("Max growth rate") and ``ODmax``
#: ("Optical density at growth saturation"), are plate-reader population measurements
#: and are deliberately absent.
CAMPOS2018_MORPHOLOGY_FEATURES: tuple[MorphologyFeature, ...] = (
    MorphologyFeature(
        symbol="<L>", name="Mean cell length", group=_MORPH, statistic=_MEAN, unit="µm"
    ),
    MorphologyFeature(
        symbol="CV_L",
        name="Cell length variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<W>", name="Mean cell width", group=_MORPH, statistic=_MEAN, unit="µm"
    ),
    MorphologyFeature(
        symbol="CV_W",
        name="Cell width variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<A>",
        name="Mean cell area",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm2",
        note="the main text calls it cross-sectional area",
    ),
    MorphologyFeature(
        symbol="CV_A",
        name="Cell area variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<V>",
        name="Mean cell volume",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm3",
        note="a quantity derived from the length and width series; the paper says only "
        "that it extracted the mean and CV of it, and does not state whether the "
        "derivation runs per cell before averaging or on the averaged dimensions",
    ),
    MorphologyFeature(
        symbol="CV_V",
        name="Cell volume variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<SA>",
        name="Mean cell surface area",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm2",
        note="derived from the length and width series, with the same open question as "
        "the mean cell volume",
    ),
    MorphologyFeature(
        symbol="CV_SA",
        name="Cell surface area variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<P>",
        name="Mean cell perimeter",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm",
    ),
    MorphologyFeature(
        symbol="CV_P",
        name="Cell perimeter variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<C>",
        name="Mean circularity",
        group=_MORPH,
        statistic=_MEAN,
        note="Appendix Table S1's caption defines it as 4*pi*A/P^2 at the single-cell "
        "level, where P stands for perimeter and A for area, so it is a dimensionless "
        "shape factor and the release states no unit for it",
    ),
    MorphologyFeature(
        symbol="CV_C",
        name="Circularity variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<Ar>",
        name="Mean aspect ratio",
        group=_MORPH,
        statistic=_MEAN,
        note="Appendix Table S1's caption defines it as the ratio of cell width over "
        "cell length at the single-cell level, so a rod scores below 1 (the released "
        "range is 0.169 to 0.571) and the release states no unit",
    ),
    MorphologyFeature(
        symbol="CV_Ar",
        name="Aspect ratio variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="<SA/V>",
        name="Mean surface area-to-volume ratio",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm-1",
        note="derived from the length and width series, with the same open question as "
        "the mean cell volume",
    ),
    MorphologyFeature(
        symbol="CV_SA/V",
        name="Surface area-to-volume ratio variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="CV_DR",
        name="Division ratio variability",
        group=_MORPH,
        statistic=_CV,
        note="the CV of the relative position of division along the cell length, over "
        "the strain's CONSTRICTED cells only. There is deliberately no mean division "
        "ratio: pole identity was unknown, so randomization would produce a mean of 0.5 "
        "even for an off-center division and the mean was judged meaningless",
    ),
    MorphologyFeature(
        symbol="<NA>",
        name="Mean nucleoid area",
        group=_MORPH,
        statistic=_MEAN,
        unit="µm2",
        note="from DAPI-stained nucleoids read with the objectDetection module of Oufti, "
        "summing the nucleoids in the cell. Appendix Table S1 lists it under the "
        "morphological features; the main text's headline count of 19 leaves it and its "
        "variability out",
    ),
    MorphologyFeature(
        symbol="CV_NA",
        name="Nucleoid area variability",
        group=_MORPH,
        statistic=_CV,
        note=_CV_NOTE,
    ),
    MorphologyFeature(
        symbol="rho_CD",
        name="Correlation in nucleoid and cell constriction",
        group=_CYCLE,
        statistic=MorphologyStatistic.pearson_correlation,
        note="the Pearson correlation coefficient between the constriction degrees of "
        "the cell and of its nucleoid, over the strain's cells with a significant "
        "constriction degree (above 0.15) only",
    ),
    MorphologyFeature(
        symbol="CDN_C0",
        name="Nucleoid constriction degree at the initiation of cell constriction",
        group=_CYCLE,
        statistic=MorphologyStatistic.regression_intercept,
        note="the intercept of a line whose slope is set by rho_CD, fitted to the same "
        "single-cell data. Unit conflict in the release's own legends: Dataset EV1's "
        "legend writes the name with '(% cell width)' and Dataset EV2's legend drops it, "
        "and the consumed EV2 values lie in [0.145, 0.741], so they are fractions of "
        "cell width rather than percentages; the consumed sheet states no unit, so none "
        "is recorded",
    ),
    MorphologyFeature(
        symbol="Rel.timing div",
        name="Relative timing of cell constriction",
        group=_CYCLE,
        statistic=MorphologyStatistic.inferred_relative_timing,
        note="inferred from the proportion of cells without any significant "
        "constriction under a steady-state cell-age assumption, so it is a relative "
        "cell-cycle age and no absolute duration follows from it. Measured on the "
        "release over the 3,949 strains that determined both: it is "
        "age(F) = -ln(1 - F/2)/ln(2) applied to the %non-div column, to a maximum "
        "absolute error of 1.3e-15",
    ),
    MorphologyFeature(
        symbol="Rel.timing nuc",
        name="Relative timing of nucleoid separation",
        group=_CYCLE,
        statistic=MorphologyStatistic.inferred_relative_timing,
        note="inferred the same way from the proportion of cells with a single "
        "nucleoid. Measured on the same 3,949 strains: it is "
        "age(F) = -ln(1 - F/2)/ln(2) applied to the %1N column, to a maximum absolute "
        "error of 1.2e-15",
    ),
    MorphologyFeature(
        symbol="%2N",
        name="Fraction of cells with 2 nucleoids",
        group=_CYCLE,
        statistic=MorphologyStatistic.fraction_of_cells,
        note="a FRACTION despite the percent sign in the symbol: the release's own "
        "legend calls it 'Fraction of cells with 2 nucleoids' and the released values "
        "lie in [0.0, 0.560], so the percent sign is part of the name and not a unit",
    ),
)

CAMPOS2018_MORPHOLOGY_ASSAY = MorphologyAssay(
    name="campos2018",
    description=(
        "Phase-contrast and DAPI imaging of the Keio single-gene deletion collection in "
        "one medium, segmented and quantified with MicrobeTracker and Oufti (Campos et "
        "al. 2018, Mol Syst Biol 14:e7573). The vocabulary is Appendix Table S1, "
        "'Features considered in this study and their associated symbols', minus its two "
        "growth features: 21 morphological and 5 cell cycle symbols, keyed by their "
        "Dataset EV2 column symbol."
    ),
    features=CAMPOS2018_MORPHOLOGY_FEATURES,
)

# --------------------------------------------------------------------------- #
# Kofoed 2015: the Lsm1-GFP P-body formation screen of the ts allele collection
# --------------------------------------------------------------------------- #
#: The one feature column of Kofoed 2015 Table S5, keyed by its header verbatim.
KOFOED2015_PBODY_SYMBOL = "Percent of cells with P-bodies"

KOFOED2015_PBODY_FEATURES: tuple[MorphologyFeature, ...] = (
    MorphologyFeature(
        symbol=KOFOED2015_PBODY_SYMBOL,
        name="Percent of cells with P-bodies",
        group=MorphologyFeatureGroup.subcellular_structure,
        statistic=MorphologyStatistic.fraction_of_cells,
        note="a FRACTION despite the word percent in the header: the released cells "
        "lie in [0.1525, 0.9804] (the workbook formats them as percentages), so "
        "'Percent' is part of the name and not a unit. The denominator is the row's "
        "own 'N' column, the cells counted for that strain, carried on the record as "
        "n_samples with sample_unit cell. A cell is scored as having P-bodies when it "
        "shows Lsm1-GFP foci in a medial focal plane after 2 hr at 37 C",
    ),
)

KOFOED2015_PBODY_ASSAY = MorphologyAssay(
    name="kofoed2015_lsm1_gfp_pbody",
    description=(
        "Live-cell fluorescence imaging of haploid yeast carrying Lsm1-GFP and one "
        "temperature-sensitive allele of an essential gene, at 100x in a medial focal "
        "plane after a 2 hr shift from 25 C to 37 C, scored by eye for the share of "
        "cells with Lsm1-GFP foci (Kofoed et al. 2015, G3 5:1879-1887). The vocabulary "
        "is the one feature column of Table S5, 'Results of Lsm1-GFP P-body formation "
        "screen', keyed by its header."
    ),
    features=KOFOED2015_PBODY_FEATURES,
)

# --------------------------------------------------------------------------- #
# Silvis 2021: the E. coli CRISPRi essential-gene morphology screen
# --------------------------------------------------------------------------- #
_MEDIAN = MorphologyStatistic.median

#: The four shape symbols Silvis 2021 Table S3 (si7.xlsx) releases per strain, in the
#: sheet's own column order. They are a MEDIAN length and width (not a mean: "calculating
#: the median cell length and width") and a robust CV of each, so the two locations go in
#: ``morphology`` and the two CVs go in ``morphology_coefficient_of_variation``. The
#: ``name`` of each is the si7.xlsx "Key" sheet's own column description, verbatim.
SILVIS2021_MORPHOLOGY_FEATURES: tuple[MorphologyFeature, ...] = (
    MorphologyFeature(
        symbol="length",
        name="Median length",
        group=_MORPH,
        statistic=_MEDIAN,
        unit="µm",
        note="the robust median cell length over the strain's cells passing "
        "segmentation, after eliminating cells with widths below 0.6 or above 2.0 µm; "
        "pole-to-pole midline length (Morphometrics)",
    ),
    MorphologyFeature(
        symbol="width",
        name="Median width",
        group=_MORPH,
        statistic=_MEDIAN,
        unit="µm",
        note="the robust median cell width over the same cells; mean perpendicular "
        "distance between contour points across the midline, excluding poles and septa",
    ),
    MorphologyFeature(
        symbol="length.CV",
        name=(
            "Coefficient of variation of length, calculated as "
            "﻿1.4826*median absolute deviation divided by the median length"
        ),
        group=_MORPH,
        statistic=_CV,
        note="a ROBUST CV: 1.4826 * median absolute deviation / median length, over the "
        "strain's cells (the authors estimate the standard deviation robustly)",
    ),
    MorphologyFeature(
        symbol="width.CV",
        name=(
            "Coefficient of variation of width, calculated as "
            "﻿1.4826*median absolute deviation divided by the median width"
        ),
        group=_MORPH,
        statistic=_CV,
        note="a ROBUST CV: 1.4826 * median absolute deviation / median width, over the "
        "same cells",
    ),
)

SILVIS2021_MORPHOLOGY_ASSAY = MorphologyAssay(
    name="silvis2021",
    description=(
        "Phase-contrast imaging of an arrayed E. coli BW25113 CRISPRi library targeting "
        "essential genes, segmented with Morphometrics (Silvis et al. 2021, mBio "
        "12:e02561-21). Each strain's cells are summarized by a robust median length and "
        "width and a robust coefficient of variation of each, over the cells passing "
        "segmentation after a 0.6-2.0 µm width filter. The vocabulary is Table S3's "
        "(si7.xlsx) four shape columns, keyed by their column header."
    ),
    features=SILVIS2021_MORPHOLOGY_FEATURES,
)

# --------------------------------------------------------------------------- #
# Handfield 2013: the RFP-marked yeast GFP collection, one row per segmented object
# --------------------------------------------------------------------------- #
_OBJECT = MorphologyStatistic.per_object_value
_CONF = MorphologyFeatureGroup.cell_confidence
_EXPR = MorphologyFeatureGroup.protein_expression

#: The header repeats ``Ramanujan`` (columns 19 and 35, counted from 1). The second sits
#: between ``Rel_contour_pixels`` and ``Rel_Red_Intensity_LogFold_Error``, so it is
#: keyed by this symbol, and its ``name`` keeps the released header.
HANDFIELD2013_SECOND_RAMANUJAN = "Ramanujan.1"

_HANDFIELD2013_UNDESCRIBED = (
    "the release names this column in its header only; neither the paper nor the "
    "deposit's read_me defines it column by column"
)

#: ``(released column, group)`` in the released column order. ``FrameID`` and ``CellID``
#: (columns 1 and 2) identify the object and ``Cell_type`` (column 22) is its class, so
#: the three are record identity and not features. Groups follow the Methods section
#: that defines the quantity: "Robust regression for ellipses" and "Cell shape"
#: (``morphological``), "Cell confidence" (``cell_confidence``) and "Protein expression
#: measurements" (``protein_expression``).
_HANDFIELD2013_COLUMNS: tuple[tuple[str, MorphologyFeatureGroup], ...] = (
    *(
        (column, _MORPH)
        for column in (
            "Guess_Center_x",
            "Guess_Center_y",
            "Guess_Eccentric_x",
            "Guess_Eccentric_y",
            "Guess_Width",
            "Guess_Area",
            "Center_x",
            "Center_y",
            "Eccentric_x",
            "Eccentric_y",
            "Width",
            "Area",
            "EdgeDistance_Radius",
        )
    ),
    *(
        (column, _CONF)
        for column in (
            "EdgeDistance_Error",
            "Density_In_Ellipse",
            "Contour_pixels",
            "Ramanujan",
            "Red_Intensity_LogFold_Error",
        )
    ),
    ("Red_Green_Correlation", _EXPR),
    ("MassCenter_x", _EXPR),
    ("MassCenter_y", _EXPR),
    ("MassCenter_center_dist", _EXPR),
    *(
        (column, _MORPH)
        for column in (
            "budneck_x",
            "budneck_y",
            "budneck_center_dist",
            "Rel_Cell_major",
            "Rel_Cell_area",
            "Rel_Cell_dist",
        )
    ),
    *(
        (column, _CONF)
        for column in (
            "Rel_EdgeDistance_Error",
            "Rel_Density_In_Ellipse",
            "Rel_contour_pixels",
            HANDFIELD2013_SECOND_RAMANUJAN,
            "Rel_Red_Intensity_LogFold_Error",
            "Cell_prob_log_factor",
            "Cell_error",
            "Cell_prob",
            "Relation_prob_log_factor",
            "Relation_error",
            "Relation_prob",
        )
    ),
    ("Rel_Cell_ID", _MORPH),
    *(
        (f"{stem}_{moment}", _EXPR)
        for stem in (
            "Red",
            "Green",
            "G_SELF_DST",
            "G_MASC_DST",
            "G_EDGE_DST",
            "G_CENT_DST",
            "G_BUDN_DST",
            "Intensity",
            "N_SELF_DST",
            "N_MASC_DST",
            "N_EDGE_DST",
            "N_CENT_DST",
            "N_BUDN_DST",
            "NR_SELF_DST",
            "NR_MASC_DST",
        )
        for moment in ("MEAN", "STDV", "SKEW", "KURT")
    ),
)

_HANDFIELD2013_NOTES: dict[str, str] = {
    HANDFIELD2013_SECOND_RAMANUJAN: (
        "the second of two columns headed 'Ramanujan' (column 35 of 103), among the "
        "'Rel_' columns that describe the related mother or bud object"
    ),
    "Rel_Cell_ID": (
        "the CellID of the related object in the same frame (the bud of a mother, the "
        "mother of a bud); -1 where the object has none. An identifier, not a "
        "measurement, kept because it is the release's only statement of the pairing"
    ),
    "Cell_prob": (
        "'We refer to this posterior probability as the 'cell probability' for each "
        "individual cell.' (Handfield 2013, Results)"
    ),
}

HANDFIELD2013_OBJECT_FEATURES: tuple[MorphologyFeature, ...] = tuple(
    MorphologyFeature(
        symbol=column,
        name="Ramanujan" if column == HANDFIELD2013_SECOND_RAMANUJAN else column,
        group=group,
        statistic=_OBJECT,
        note=_HANDFIELD2013_NOTES.get(column, _HANDFIELD2013_UNDESCRIBED),
    )
    for column, group in _HANDFIELD2013_COLUMNS
)

HANDFIELD2013_OBJECT_ASSAY = MorphologyAssay(
    name="handfield2013_gfp_collection_object_features",
    description=(
        "Confocal two-channel imaging (Opera, PerkinElmer) of the yeast GFP collection "
        "carrying an RPL39pr-tdTomato RFP marker at the HO locus, segmented on the RFP "
        "channel by the authors' own pipeline (Handfield et al. 2013, PLoS Comput Biol "
        "9:e1003085). The vocabulary is the header of the authors' 'Complete Cell "
        "Feature Table' (HOwtdata.tar.gz, one tab-separated file per well, one row per "
        "identified object): its 103 columns minus FrameID, CellID and Cell_type, which "
        "identify and class the object. Every value is one object's own number."
    ),
    features=HANDFIELD2013_OBJECT_FEATURES,
    object_classes={
        "m": "mother (the larger part of a budding cell)",
        "b": "bud (the smaller part of a budding cell)",
        "d": "daughter (an unbudded cell still adjacent to its originating cell)",
        "l": "lone (an unbudded cell)",
        "a": "artifact (an identified object the pipeline classed as not a cell)",
    },
)

#: Every morphology assay a phenotype record may name. An assay is added here
#: with its own vocabulary; nothing widens an existing one.
MORPHOLOGY_ASSAYS: dict[str, MorphologyAssay] = {
    CAMPOS2018_MORPHOLOGY_ASSAY.name: CAMPOS2018_MORPHOLOGY_ASSAY,
    HANDFIELD2013_OBJECT_ASSAY.name: HANDFIELD2013_OBJECT_ASSAY,
    KOFOED2015_PBODY_ASSAY.name: KOFOED2015_PBODY_ASSAY,
    SILVIS2021_MORPHOLOGY_ASSAY.name: SILVIS2021_MORPHOLOGY_ASSAY,
}


def morphology_assay(name: str) -> MorphologyAssay:
    """The assay ``name`` declares, or a ``KeyError`` naming the registered assays."""
    try:
        return MORPHOLOGY_ASSAYS[name]
    except KeyError:
        raise KeyError(
            f"unknown bacterial morphology assay {name!r}; registered assays are "
            f"{sorted(MORPHOLOGY_ASSAYS)}"
        ) from None


__all__ = [
    "CAMPOS2018_MORPHOLOGY_ASSAY",
    "CAMPOS2018_MORPHOLOGY_FEATURES",
    "HANDFIELD2013_OBJECT_ASSAY",
    "HANDFIELD2013_OBJECT_FEATURES",
    "HANDFIELD2013_SECOND_RAMANUJAN",
    "KOFOED2015_PBODY_ASSAY",
    "KOFOED2015_PBODY_FEATURES",
    "KOFOED2015_PBODY_SYMBOL",
    "SILVIS2021_MORPHOLOGY_ASSAY",
    "SILVIS2021_MORPHOLOGY_FEATURES",
    "MORPHOLOGY_ASSAYS",
    "MorphologyAssay",
    "MorphologyFeature",
    "MorphologyFeatureGroup",
    "MorphologyStatistic",
    "morphology_assay",
]
