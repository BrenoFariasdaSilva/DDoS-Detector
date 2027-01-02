<!--
================================================================================
Historical Credit Evidence (index.md)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Defines the root partition for unresolved authorship and creation dates.

Core capabilities:
    - Binds each historical claim to one file, extracted header and public source.
    - Supports additional lowercase kebab-case Markdown files beside this index.

Usage:
    - Give every partition a complete inline header and the same visible heading.
    - Leave a blank line before each record. Use nine consecutive Markdown bullets.
        Start each line with a hyphen and space, the exact label, a colon and one space.
    - Use Partition and Path for the literal repository-relative partition and target.
    - Use Source SHA-256 and Header SHA-256 for lowercase digests of Git blob bytes
        and UTF-8 extracted header text with LF separators and no terminal newline.
    - Use Reason for ambiguous, unavailable, imported or credit mismatch.
        Author and Created must repeat the original header values exactly.
    - Use URL for a public HTTPS GitHub commit permalink with 40 lowercase hex digits.
        Rationale must explain how the source establishes the original credit.
        Include at least five distinct words, ignoring case and numbers.

Outputs:
    - The reader returns structural matches only. Empty partitions grant no credit.

Notes & conventions:
    - Omit private addresses. Never replace established credits to fit Git metadata.
    - Require independent PR review before accepting each addition or change.
        Reviewers must inspect the cited source, dates, identities and any imports.
        A structural match cannot establish historical accuracy.

Execution Modes:
    - Offline verification uses committed records without contacting evidence providers.

TODOs:
    - Add historical records only with the corresponding file migrations.

Dependencies:
    - Scripts.header_credits requires inventory bytes and extracted attribution evidence.
-->

# Historical credit evidence
