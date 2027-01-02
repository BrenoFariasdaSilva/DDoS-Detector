<!--
================================================================================
Protected File Header Manifest (manifest.md)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Provides the required root partition for headers stored outside protected files.

Core capabilities:
    - Keeps file-specific attribution separate from artifacts that must retain exact bytes.
    - Allows additional partitions beside this file under docs/headers.

Usage:
    - Give each partition a lowercase kebab-case Markdown filename and its own inline header.
    - After the heading, leave one blank line before each record fenced with three tildes and text.
    - Inside each fence put Path, Reason and SHA-256 on separate lines in that order.
        Follow each label with a colon, one space and its exact value.
    - Start the full ten-field header on the next line. Close the fence with three tildes.

Outputs:
    - Reading this manifest writes nothing. Empty partitions grant no coverage.

Notes & conventions:
    - Use UTF-8, repository-relative paths and lowercase SHA-256 of unmodified Git blobs.
    - Verify the original attribution and actual file behavior before adding any record.

Execution Modes:
    - No standalone execution. Scripts.header_mappings validates all partitions together.

TODOs:
    - Populate records only after each protected file receives independent review.

Dependencies:
    - Requires the repository inventory and the reason policy in Scripts.header_mappings.
-->

# File header mappings
