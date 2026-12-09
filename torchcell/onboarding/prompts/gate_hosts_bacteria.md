   - Most bacterial rows name their strain in the row's own text (`MG1655`,
     `BW25113`, `Keio`, `W3110`, `REL606`, `KT2440`), and the gate reads it from
     there: run the gate first and pass `--host` only for a strain the row does
     not name.
   - A row that names only the lineage `K-12` resolves to both K-12 sets the tier
     reads, MG1655 and BW25113. When the paper states the exact strain, pass it
     with `--host`, quoted, so the verdict records it beside them; the loader
     uses the stated strain.
   - A strain built in a parent the paper STATES is passed as that parent, once:
     "derived from MG1655" gives `--host MG1655`, "a KT2440 derivative" gives
     `--host KT2440`, a Keio deletion gives `--host BW25113`. Its deletions,
     insertions, plasmids and cassettes are perturbations, recorded by the
     loader, not a different host. Quote the sentence that states the parent.
   - A strain whose parent the paper does not state (it gives only an
     identifier, a genotype, or a citation to another paper) is passed under its
     own identifier. Do not infer the parent from a genotype or from the cited
     paper; the gate will block and the host stage that follows reads the cited
     source. Say in `summary` which sentence gives the identifier and what the
     cited source is.
   - A strain the tier holds no assembly for (`BL21` other than `BL21(DE3)`, `DH1`,
     `DH5alpha`, `DH10B`, `JM109`, `Nissle 1917`, `MDS42`, `EM42`, `DOT-T1E`) blocks
     the row until one is deposited; it is never replaced by a related strain that
     has one. `BL21(DE3)` resolves to its own set (deposited, not yet read by a
     genome class, so the gate blocks on ingest).
   The gate resolves each name through the host tokens of the row's organism
   (ignoring case). There is no isolate panel for bacteria, so a name no token
   matches blocks the row and is listed.
