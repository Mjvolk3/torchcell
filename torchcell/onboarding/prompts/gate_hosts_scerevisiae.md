   - A natural isolate, or a parent of a cross, is passed under its own full
     name as the paper prints it (`YJM975`, `RM11-1a`, never an abbreviation the
     paper defines such as `BY` or `RM`). For a panel pass every isolate, read
     from the SI table, not typed from memory.
   - A lab strain built in a background the paper STATES is passed as that
     background, once: "YPW1139 was derived from S288c" gives `--host S288C`,
     "in the BY4741 background" gives `--host BY4741`. Its engineered changes are
     perturbations, recorded by the loader, not a different host. Quote the
     sentence that states the background.
   - A lab strain whose background the paper does not state (it gives only an
     identifier, a genotype, or a citation to another paper) is passed under its
     own identifier. Do not infer the background from a genotype or from the
     cited paper; the gate will block and the host stage that follows reads the
     cited source. Say in `summary` which sentence gives the identifier and what
     the cited source is.
   The gate resolves each name through the host tokens (ignoring case) and then
   by exact isolate name against Peter 2018 Table S1; a name it cannot place
   blocks the row and is listed.
