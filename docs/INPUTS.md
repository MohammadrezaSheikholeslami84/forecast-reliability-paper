# External input contract

The lightweight table/figure scripts need only `results/`. Scientific replays also require point-in-time adjusted prices (`daily.parquet` where specified), observed VIX/audit tables, frozen fold/seed forecasts, eligible-stock universes and dates, and the saved return/weight/source registries named by each notebook. Notebook-local SHA256 and count checks remain authoritative.

Copy `private-input-aliases.example.json` outside Git, fill only the aliases needed for the chosen notebook, and set `RESEARCH_INPUT_BINDINGS` to that file. Use forward-slash paths when supplying source-code path aliases. A leading notebook cell installs an IPython pre-execution input transformer that restores those local bindings; it does not waive any source-lock assertion or change numerical policies. Original owner strings are never stored in the public template. A missing required alias raises an explicit error before the affected cell executes.

These source aliases are not credentials. Vendor tokens belong in environment variables/platform secrets, never the bindings file. The bindings file is intentionally ignored by Git. Inspect every requested external resource before enabling a source notebook's optional network/download step. Source notebooks may contain heavy training or arithmetic workloads; reading a source is not authorization to rerun every historical experiment.

No raw licensed vendor panel or large checkpoint bundle is included. Accordingly, this repository supports compact-result inspection and the included table-based plots immediately; full upstream model training is conditional on obtaining the documented inputs and original environments. Do not present missing external data as an end-to-end reproduction success.

The public static checker can also accept a local newline-delimited `REVIEW_PRIVATE_IDENTITY_TERMS` environment value. Do not commit the author-specific search terms themselves: even a split/encoded search pattern could reveal identity.
