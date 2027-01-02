"""Maintain independent approvals for CLI rollout. Read as data without importing."""

REVIEWS = r"""
[
  {
    "path": "demo.py",
    "sha256": "685c9c780da797165675690f72fc6ebcc1399e5b0cbde5d794833ac0ea64bc32",
    "entries": ["python -B demo.py", "python -B -m demo"],
    "pending": ""
  },
  {
    "path": "Scripts/help_demo.py",
    "sha256": "e1e059eaf98d9011f9e091881321473e0c07c631ea2c095d274870389633c988",
    "entries": ["python -B demo.py", "python -B -m demo"],
    "pending": ""
  },
  {
    "path": "demo_recovery.py",
    "sha256": "bc4e17a4057f814740445ae7a751f586ee9533c602bf8e8201fb6d12188a716b",
    "entries": ["python -B demo_recovery.py", "python -B -m demo_recovery"],
    "pending": ""
  },
  {
    "path": "Scripts/help_demo_recovery.py",
    "sha256": "29575097c033be83fb8ece75f53dbde309f4bb9e36ecb099307a003a327aa209",
    "entries": ["python -B demo_recovery.py", "python -B -m demo_recovery"],
    "pending": ""
  },
  {
    "path": "Scripts/demo_dashboard_check.py",
    "sha256": "02af24fc45f7303541198a24f56b1382e866aac0b1d64c4f155576263945af89",
    "entries": ["python -B Scripts/demo_dashboard_check.py", "python -B -m Scripts.demo_dashboard_check"],
    "pending": ""
  },
  {
    "path": "Scripts/demo_dashboard_help.py",
    "sha256": "be51e33c135866fe61fc549affee6ff6368c1867d94f45e59a5eccd0398cca03",
    "entries": ["python -B Scripts/demo_dashboard_check.py", "python -B -m Scripts.demo_dashboard_check"],
    "pending": ""
  },
  {
    "path": "Scripts/help_dashboard_demo.py",
    "sha256": "00ba1842a43419527fa25ac119f50927015cc23f3180c4acd2ba550614821bbe",
    "entries": ["python -B Scripts/demo_dashboard_check.py", "python -B -m Scripts.demo_dashboard_check"],
    "pending": ""
  },
  {
    "path": "Scripts/benchmark_pipeline.py",
    "sha256": "382b9bf813438af881e062e2ab72634c915d6d50841159e825a26ece00bf0d2d",
    "entries": ["python -B -m Scripts.benchmark_pipeline", "benchmark-pipeline"],
    "pending": ""
  },
  {
    "path": "utils/benchmark_options.py",
    "sha256": "31942142fdd83527ea0c6c53c588e745b10bbd27203c2eb0eaffd73fcc514bb4",
    "entries": ["python -B -m Scripts.benchmark_pipeline", "benchmark-pipeline"],
    "pending": ""
  },
  {
    "path": "Scripts/help_benchmark.py",
    "sha256": "fe460b4bdb479dc03567a29b2f62bd1022ace65e3035428a9fc7611561b20aa2",
    "entries": ["python -B -m Scripts.benchmark_pipeline", "benchmark-pipeline"],
    "pending": ""
  },
  {
    "path": "Scripts/reproduction.py",
    "sha256": "b06840c8422a38cd170fff84d7810b2c85dda4eeafacd2c24f34297f5635223a",
    "entries": ["python -B -m Scripts.reproduction", "reproduction-package", "reproduction-verify"],
    "pending": ""
  },
  {
    "path": "Scripts/help_reproduction.py",
    "sha256": "7f5e2a95aed7e6ff004d00d5706708a9cf110538476b6bc98de2d0d76da9fd36",
    "entries": ["python -B -m Scripts.reproduction", "reproduction-package", "reproduction-verify"],
    "pending": ""
  },
  {
    "path": "Scripts/imports_placement.py",
    "sha256": "8d85c2887fb2b061e06a46864b4c65e197aef0c38c869ed0af0da87d73bd99d4",
    "entries": [
      "imports_placement",
      "python -B Scripts/imports_placement.py",
      "python -B -m Scripts.imports_placement"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/imports_scanner.py",
    "sha256": "3c60f98b4ae92f6ceabf04c7b546c54aca06c3f78deb03ddeba036d473e152f5",
    "entries": [
      "imports_scanner",
      "python -B Scripts/imports_scanner.py",
      "python -B -m Scripts.imports_scanner"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/readme_sections_committer.py",
    "sha256": "57570337199df5ba485051d3681ec58a90bdf67fd9fc4ba8c3cfa6a0606bdb8a",
    "entries": [
      "readme_committer",
      "python -B Scripts/readme_sections_committer.py",
      "python -B -m Scripts.readme_sections_committer"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/standalone_comments_cleaner.py",
    "sha256": "111641367e6ecf99bbea3a06a5371f69368496af9b2b9a85224ec5fd7583ee63",
    "entries": [
      "standalone_comments_cleaner",
      "python -B Scripts/standalone_comments_cleaner.py",
      "python -B -m Scripts.standalone_comments_cleaner"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/unused_functions_finder.py",
    "sha256": "71ca9975a6faeae70d03023de8fa567da824976915ad311bf0b4c259c6476c96",
    "entries": [
      "unused_functions_finder",
      "python -B Scripts/unused_functions_finder.py",
      "python -B -m Scripts.unused_functions_finder"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/comments_standardizer.py",
    "sha256": "b45e46dc7bb8b0e7aff8897769e1ce770af1c3b73acdcb3530acc718f2915a35",
    "entries": [
      "comments_standardizer",
      "python -B Scripts/comments_standardizer.py",
      "python -B -m Scripts.comments_standardizer"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/configuration_sections_standardizer.py",
    "sha256": "f3b155155ea2f806d358b795909ece152f23f36a4ebc25aaaadefc1e2e8043fa",
    "entries": [
      "configuration_sections_standardizer",
      "python -B Scripts/configuration_sections_standardizer.py",
      "python -B -m Scripts.configuration_sections_standardizer"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/function_order_validator.py",
    "sha256": "cfe911764531bca282e1929e35578ce8206d4b77c47a76d46c0bbd96e40c5e43",
    "entries": [
      "function_order_validator",
      "python -B Scripts/function_order_validator.py",
      "python -B -m Scripts.function_order_validator"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/function_size_reporter.py",
    "sha256": "321579fbf08b965cb8090b7c343088d1f66cb04d19d712cacff78de6e5a8ee16",
    "entries": [
      "function_size_reporter",
      "python -B Scripts/function_size_reporter.py",
      "python -B -m Scripts.function_size_reporter"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/functions_committer.py",
    "sha256": "39028f44ecb9ebf894965f5de66de48c3261eb97486dab3ec27351387863b139",
    "entries": [
      "functions_committer",
      "python -B Scripts/functions_committer.py",
      "python -B -m Scripts.functions_committer"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/maintenance_help.py",
    "sha256": "dda25dc8b8464b031e24e6eb4422f9b6c57ae8151cb2121647f26baa02de8164",
    "entries": [
      "python -B -m Scripts.imports_placement",
      "python -B -m Scripts.imports_scanner",
      "python -B -m Scripts.readme_sections_committer",
      "python -B -m Scripts.standalone_comments_cleaner",
      "python -B -m Scripts.unused_functions_finder",
      "imports_placement",
      "python -B Scripts/imports_placement.py",
      "imports_scanner",
      "python -B Scripts/imports_scanner.py",
      "readme_committer",
      "python -B Scripts/readme_sections_committer.py",
      "standalone_comments_cleaner",
      "python -B Scripts/standalone_comments_cleaner.py",
      "unused_functions_finder",
      "python -B Scripts/unused_functions_finder.py",
      "python -B -m Scripts.comments_standardizer",
      "python -B -m Scripts.configuration_sections_standardizer",
      "python -B -m Scripts.function_order_validator",
      "python -B -m Scripts.function_size_reporter",
      "python -B -m Scripts.functions_committer",
      "comments_standardizer",
      "python -B Scripts/comments_standardizer.py",
      "configuration_sections_standardizer",
      "python -B Scripts/configuration_sections_standardizer.py",
      "function_order_validator",
      "python -B Scripts/function_order_validator.py",
      "function_size_reporter",
      "python -B Scripts/function_size_reporter.py",
      "functions_committer",
      "python -B Scripts/functions_committer.py"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/help_maintenance.py",
    "sha256": "6db4b51de9912994527e6857792174a37a4884f27ff5ee9a9ac4e333ef408196",
    "entries": [
      "python -B -m Scripts.imports_placement",
      "python -B -m Scripts.imports_scanner",
      "python -B -m Scripts.readme_sections_committer",
      "python -B -m Scripts.standalone_comments_cleaner",
      "python -B -m Scripts.unused_functions_finder",
      "imports_placement",
      "python -B Scripts/imports_placement.py",
      "imports_scanner",
      "python -B Scripts/imports_scanner.py",
      "readme_committer",
      "python -B Scripts/readme_sections_committer.py",
      "standalone_comments_cleaner",
      "python -B Scripts/standalone_comments_cleaner.py",
      "unused_functions_finder",
      "python -B Scripts/unused_functions_finder.py",
      "python -B -m Scripts.comments_standardizer",
      "python -B -m Scripts.configuration_sections_standardizer",
      "python -B -m Scripts.function_order_validator",
      "python -B -m Scripts.function_size_reporter",
      "python -B -m Scripts.functions_committer",
      "comments_standardizer",
      "python -B Scripts/comments_standardizer.py",
      "configuration_sections_standardizer",
      "python -B Scripts/configuration_sections_standardizer.py",
      "function_order_validator",
      "python -B Scripts/function_order_validator.py",
      "function_size_reporter",
      "python -B Scripts/function_size_reporter.py",
      "functions_committer",
      "python -B Scripts/functions_committer.py"
    ],
    "pending": ""
  },
  {
    "path": "utils/service_setup.py",
    "sha256": "98b33ddb0d1df9939e2ab90f882a7a8dd784acef0dc8fb2f4c4f90afcbe2a905",
    "entries": ["python -B -m utils.service_setup", "python -B utils/service_setup.py"],
    "pending": ""
  },
  {
    "path": "utils/service_cli.py",
    "sha256": "966ba8bcd8e3d34685fb51505249a0277cd5794cacaf96b12e22e55e65cf3778",
    "entries": ["python -B -m utils.service_setup", "python -B utils/service_setup.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_service.py",
    "sha256": "1109dfd5c4adb990d02d0c5e90ac4be4951c4f83c794d6e893d5d053eae445da",
    "entries": ["python -B -m utils.service_setup", "python -B utils/service_setup.py"],
    "pending": ""
  },
  {
    "path": "utils/table_images.py",
    "sha256": "5159a6da497a2589ead629e8d25861bc3c522f201f1690c9b44759f7ece2be99",
    "entries": ["python -B -m utils.table_images", "python -B utils/table_images.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_table_images.py",
    "sha256": "2306569f3e05f117c1f2caa652d07ccbc48d6ebd746808793fa5aebd12718eba",
    "entries": ["python -B -m utils.table_images", "python -B utils/table_images.py"],
    "pending": ""
  },
  {
    "path": "wgangp.py",
    "sha256": "364f0d48875dd326f47550ff3a673a3f710dee4c1b7f682006434ecd789e1e25",
    "entries": ["python wgangp.py", "wgangp"],
    "pending": ""
  },
  {
    "path": "utils/wgangp_cli.py",
    "sha256": "b2db2d315478bf7bc56e1dd68d8813eb0d7c814175775a5d9b0c94a22a666ebd",
    "entries": ["python wgangp.py", "wgangp"],
    "pending": ""
  },
  {
    "path": "Scripts/help_wgangp.py",
    "sha256": "4dad9fdc16235f87b9e320f80dd2c179a0bdd7e6b9babc6c589037613e813d4f",
    "entries": ["python wgangp.py", "wgangp"],
    "pending": ""
  },
  {
    "path": "telegram_bot.py",
    "sha256": "810b9cd103b71667da5672a65b5e2e350296050d2a0fa3932ea60eba89bdcf0a",
    "entries": ["python telegram_bot.py", "telegram_bot"],
    "pending": ""
  },
  {
    "path": "utils/telegram_bot_cli.py",
    "sha256": "570d34fc3f1d3448743f7fbfc5cda388ce63529b0b837811e06fe99ae0d169b9",
    "entries": ["python telegram_bot.py", "telegram_bot"],
    "pending": ""
  },
  {
    "path": "Scripts/help_bot.py",
    "sha256": "4819f390d385667123d4cedcc617a1b34de3202e20b973e1bedaca9bffac6fec",
    "entries": ["python telegram_bot.py", "telegram_bot"],
    "pending": ""
  },
  {
    "path": "utils/stacking/memory_cli.py",
    "sha256": "35364e44ffa5ffe22a3eba3f39751100b0a6f0a10ef1d77e311e0be359e2b1b1",
    "entries": ["python -B -m utils.stacking.memory_telemetry"],
    "pending": ""
  },
  {
    "path": "utils/stacking/memory_telemetry.py",
    "sha256": "88e14c9c6d34a1c97bf403b005a1c036cb586343b59b32a95f19dae67a748812",
    "entries": ["python -B -m utils.stacking.memory_telemetry"],
    "pending": ""
  },
  {
    "path": "Scripts/help_memory.py",
    "sha256": "4002e6192924880ed1f8075ff9df8ef9327c584ce67bfbb02f98cb69f87bfc9d",
    "entries": ["python -B -m utils.stacking.memory_telemetry"],
    "pending": ""
  },
  {
    "path": "utils/stacking/run_selection.py",
    "sha256": "5e032b1f1761dc77231443424f86ee8e5a3e5db148c73b93724a536cc38a0fdd",
    "entries": ["python stacking.py", "stacking", "stacking-full"],
    "pending": ""
  },
  {
    "path": "stacking.py",
    "sha256": "b9f639daf3dc461e04f3d8b78e1e4855579532c7cb45b4c6cda8aaddfcc79ad6",
    "entries": ["python stacking.py", "stacking", "stacking-full"],
    "pending": ""
  },
  {
    "path": "utils/stacking/cli_config.py",
    "sha256": "6e258d39ea3d1f521401de8e382ffe8c80e7f0861124379d60b61893d51a2e6e",
    "entries": ["python stacking.py", "stacking", "stacking-full"],
    "pending": ""
  },
  {
    "path": "Scripts/zenodo_publish.py",
    "sha256": "e44208b498b6474fce9c2d4da555e23071fe4b5250dfcff4f89d0d7e24ee88ca",
    "entries": ["python -m Scripts.zenodo_publish", "zenodo-publish"],
    "pending": ""
  },
  {
    "path": "Scripts/help_publication.py",
    "sha256": "cfb345e349719f846931c87b8816888a745d200ea3653b5de529af414d0035c5",
    "entries": ["python -m Scripts.zenodo_publish", "zenodo-publish"],
    "pending": ""
  },
  {
    "path": "Scripts/cli_publication_flags.py",
    "sha256": "dc457e030d1cab94134d3d1c89ec5f06fc18018f0b77cd68d8233968600c850b",
    "entries": ["python -m Scripts.zenodo_publish", "zenodo-publish"],
    "pending": ""
  },
  {
    "path": "Scripts/zenodo_bundle.py",
    "sha256": "ea74f7fe3379e6f597d35c7ed78a6f92d7a3edccdcee50f779b696602f61cf9b",
    "entries": ["python -m Scripts.zenodo_bundle", "zenodo-bundle-all", "zenodo-bundle-dataset"],
    "pending": ""
  },
  {
    "path": "Scripts/zenodo_roots.py",
    "sha256": "65ca1b0f7ceae2d044cd6f845e9a7d99d5334bb396816d8c63d293df2e08d896",
    "entries": ["python -m Scripts.zenodo_bundle", "zenodo-bundle-all", "zenodo-bundle-dataset"],
    "pending": ""
  },
  {
    "path": "Scripts/help_bundle.py",
    "sha256": "32fbc3c44ba472a4a31bb6488222886fb623f5b2e2887785aeca7be4cf955764",
    "entries": ["python -m Scripts.zenodo_bundle", "zenodo-bundle-all", "zenodo-bundle-dataset"],
    "pending": ""
  },
  {
    "path": "Scripts/help_stacking.py",
    "sha256": "39f336efa2d0910f8eb70e0e2cf61628425f89124d0d196e9ddb0f9a4192ba41",
    "entries": ["python stacking.py", "stacking", "stacking-full"],
    "pending": ""
  },
  {
    "path": "Scripts/parser_metadata.py",
    "sha256": "ef69b1260ae5440d0ebee21e92f84a83412de95f94bef5f2d27b0cfd4b755ad1",
    "module": "ArgumentParser appears only in annotations. This helper inspects parsers and reads no CLI input."
  },
  {
    "path": "download_datasets.sh",
    "sha256": "d9ef5fde68e0abb2394a0b2671ed39c707d8dc1bcc75a002e422082fba8d5f3d",
    "entries": ["download_datasets"],
    "pending": ""
  },
  {
    "path": "main.py",
    "sha256": "0ce315819cdc0e3a1863883f0127b8666e18c535b867139e6336ad4418c6fd78",
    "entries": ["all", "main", "python main.py"],
    "pending": ""
  },
  {
    "path": "utils/baseline_cli.py",
    "sha256": "93d19fb20a20e6c86385454595259e3a9e599a76ba19c6c0ad6808d1a2734ea0",
    "entries": ["all", "main", "python main.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_main.py",
    "sha256": "9159df571bd1ee57d8a003f2ad0b480fe4bd54dede431c92de0015990676ab6b",
    "entries": ["all", "main", "python main.py"],
    "pending": ""
  },
  {
    "path": "dataset_converter.py",
    "sha256": "44d0e6895c9d03bc0493a1de12b611dd18f33a977a80425b34fab71ed28b27f4",
    "entries": ["dataset_converter", "python dataset_converter.py"],
    "pending": ""
  },
  {
    "path": "utils/converter_cli.py",
    "sha256": "24cf60bd081898b28b117664b78d988c815f4d6b4c778ea7ddbc4e7cd8e9dae5",
    "entries": ["dataset_converter", "python dataset_converter.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_converter.py",
    "sha256": "60ed8f31032fa93ab68f9e7447d5464cb7ab24f0e5b59d2f68063227192bbaa6",
    "entries": ["dataset_converter", "python dataset_converter.py"],
    "pending": ""
  },
  {
    "path": "dataset_descriptor.py",
    "sha256": "6a5a1f994e2e1026ee4fd20e3582ef3591af514b3540c5a63a0dbfa533bc27e4",
    "entries": ["dataset-descriptor", "dataset_descriptor", "python dataset_descriptor.py"],
    "pending": ""
  },
  {
    "path": "utils/descriptor_cli.py",
    "sha256": "2c3d99073d1a384f07a3cfa19b7c0516b8a124baf7c2ad0a4ac42b9e42cddb7a",
    "entries": ["dataset-descriptor", "dataset_descriptor", "python dataset_descriptor.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_descriptor.py",
    "sha256": "b621b1393f9d6477ba32acc4abb849d784afa227228baa2fc31192eabd512072",
    "entries": ["dataset-descriptor", "dataset_descriptor", "python dataset_descriptor.py"],
    "pending": ""
  },
  {
    "path": "hyperparameters_optimization.py",
    "sha256": "ca5ac0604427ed1ca0c62f7f79b2b9052330b93af37013c5fa5df6a58f3ceafb",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py"],
    "pending": ""
  },
  {
    "path": "utils/hpo_cli.py",
    "sha256": "205ecd94a50cc16609e6fb24efd611fab19999fae104ac47ae161262c2758849",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py"],
    "pending": ""
  },
  {
    "path": "utils/hpo_controls.py",
    "sha256": "e80c77b0ecead2de3d06f44175664fa115ee4522bd7483ce2342b240e1430370",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_search.py",
    "sha256": "0aedbc881abad1611e0aea219e8980d518509dd817a97e114c1c628f59383fb3",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_scheduling.py",
    "sha256": "d17539e90d50dadc13da13cf8b131fd4602e8d01d804192ab4a7301bc4e89b34",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py"],
    "pending": ""
  },
  {
    "path": "utils/stacking/target_resolution.py",
    "sha256": "4c8cbc1621242379ec398e8ded8a34cc42b7f67f78548989a6868dc703c9e282",
    "entries": ["hyperparameters_optimization", "python hyperparameters_optimization.py",
                "python stacking.py", "stacking", "stacking-full"],
    "pending": ""
  },
  {
    "path": "extratrees.py",
    "sha256": "fa1ec9aaccd237355fb14736cd8ac3dfbdb2c9d338bb9ff7f5cf0f43f6adc970",
    "entries": ["extratrees", "python extratrees.py"],
    "pending": ""
  },
  {
    "path": "utils/extratrees_cli.py",
    "sha256": "718566101061bc9d18574442e62e7ad02bf555588b241e342ce96a80d07f0eb5",
    "entries": ["extratrees", "python extratrees.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_extratrees.py",
    "sha256": "3331dbceb33af68bbf7af4a5a33421313fd44d60afa49e7c4d6e2e838fcd4f43",
    "entries": ["extratrees", "python extratrees.py"],
    "pending": ""
  },
  {
    "path": "pca.py",
    "sha256": "e9fa1fde268cd9eba35661484c7143d96d22042094bac8e6558607cb9bfa6bd3",
    "entries": ["pca", "python pca.py"],
    "pending": ""
  },
  {
    "path": "utils/pca_cli.py",
    "sha256": "941450d4b40b602ce4528347b785c1c087b6b3d057ae60058ff6f623d8b88a5e",
    "entries": ["pca", "python pca.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_pca.py",
    "sha256": "6b0318c75d811f6a8457f74a383b41986f6b1330a95e43b10ad2d3f8e15d9cc4",
    "entries": ["pca", "python pca.py"],
    "pending": ""
  },
  {
    "path": "rfe.py",
    "sha256": "54064256373be07ff2e2f4a7941f0112bc75e7fc9b903806008ab21baf9254be",
    "entries": ["rfe", "python rfe.py"],
    "pending": ""
  },
  {
    "path": "utils/rfe_cli.py",
    "sha256": "a4b1fcbef7b2ff61713fe8e1982c88c85a16aa213dfa5726550d47689137ca21",
    "entries": ["rfe", "python rfe.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_rfe.py",
    "sha256": "329d47cf7d589f1bb9958509967bb550f82c085389b4e95eacc9a76cd7d9f5ae",
    "entries": ["rfe", "python rfe.py"],
    "pending": ""
  },
  {
    "path": "genetic_algorithm.py",
    "sha256": "1406225e5784062c97932ea53370cc416339eb561ba458bf2497515b11c4de3c",
    "entries": ["genetic_algorithm", "python genetic_algorithm.py"],
    "pending": ""
  },
  {
    "path": "utils/ga_cli.py",
    "sha256": "205112a753c2886ee57db447eddc8b4c5927dd32cf717b1da3301726447be79c",
    "entries": ["genetic_algorithm", "python genetic_algorithm.py"],
    "pending": ""
  },
  {
    "path": "Scripts/help_ga.py",
    "sha256": "be0184504a7c7600f2afc06a97c1f067c7abe007b1cccee16325c23efb669b87",
    "entries": ["genetic_algorithm", "python genetic_algorithm.py"],
    "pending": ""
  },
  {
    "path": "utils/oom_supervisor.py",
    "sha256": "a323af0b223222c498cad31fa622f48d454de1512e23ac9d07de520bbd3946fd",
    "entries": ["dataset-descriptor", "dataset_descriptor", "python dataset_descriptor.py"],
    "pending": "Other supervised launchers await review."
  },
  {
    "path": "utils/boot_policy.py",
    "sha256": "80eaab9a03f8e6aead172ee0da0831ff945c076ffbb83a2d325a9eb81cb9e925",
    "entries": ["all", "main", "dataset_converter", "dataset-descriptor", "dataset_descriptor",
                "python dataset_converter.py", "python dataset_descriptor.py",
                "hyperparameters_optimization", "python hyperparameters_optimization.py",
                "extratrees", "genetic_algorithm", "pca", "python extratrees.py",
                "python genetic_algorithm.py", "python main.py", "python pca.py", "python rfe.py",
                "python stacking.py", "python wgangp.py", "rfe", "stacking", "stacking-full", "wgangp"],
    "pending": "Other boot policy consumers await review."
  },
  {
    "path": "utils/oom_policy.py",
    "sha256": "293d543577db748b721a8897e6654906daad9f11a060bdfe9fdc94e1132ac003",
    "entries": ["all", "main", "dataset_converter", "dataset-descriptor", "dataset_descriptor",
                "python dataset_converter.py", "python dataset_descriptor.py",
                "hyperparameters_optimization", "python hyperparameters_optimization.py",
                "extratrees", "genetic_algorithm", "pca", "python extratrees.py",
                "python genetic_algorithm.py", "python main.py", "python pca.py", "python rfe.py",
                "python stacking.py", "python wgangp.py", "rfe", "stacking", "stacking-full", "wgangp"],
    "pending": "Other restart policy consumers await review."
  },
  {
    "path": "utils/provenance_options.py",
    "sha256": "efabf8f01905da461862862ac3ad3c18305c2406c601cca81b1e749a2b09d877",
    "entries": ["python -B -m Scripts.reproduction", "python -B -m Scripts.benchmark_pipeline",
                "benchmark-pipeline", "reproduction-package", "reproduction-verify",
                "python -B demo.py", "python -B -m demo",
                "python -B demo_recovery.py", "python -B -m demo_recovery",
                "all", "main", "dataset_converter", "dataset-descriptor", "dataset_descriptor",
                "python dataset_converter.py", "python dataset_descriptor.py",
                "hyperparameters_optimization", "python hyperparameters_optimization.py",
                "extratrees", "genetic_algorithm", "pca", "python extratrees.py",
                "python genetic_algorithm.py", "python main.py", "python pca.py", "python rfe.py",
                "python stacking.py", "python wgangp.py", "rfe", "stacking", "stacking-full", "wgangp"],
    "pending": "Other producers and artifact consumers await review."
  },
  {
    "path": "Scripts/make_check_help.py",
    "sha256": "df3c8c891bcb668e711c1003737fdc7d6e964af01e0878966ff52da142b88458",
    "entries": ["check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/check_help.py",
    "sha256": "f5bed23845259d3261666f34e569dfd2b4cc2a69bb8574c195b1e6359d83372b",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_options.py",
    "sha256": "3f79fda3a7e164838ea229c87239e7bfe634575ce49ee13a6eef2a289911487f",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_verification.py",
    "sha256": "bba314a934b73ca8d009287e872c094a87c6fd120d51b1151d344d8ed5e918fc",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "website/functions/api/star.js",
    "sha256": "4cb190804acf1728f0c2f60eaba6b1b7028df64672cf36ed0f5073901fe25e3e",
    "module": "Pages supplies HTTP requests and bindings to the star handler. No command arguments are read."
  },
  {
    "path": "website/star.test.js",
    "sha256": "ed8924e7f3f42eefb0c3f35b14563d09b44da792d8922df37538f1f0dd83765f",
    "module": "Node runs synthetic star transactions through its test runner without a script argument parser."
  },
  {
    "path": "website/build.test.js",
    "sha256": "0066e4779fe49dd6f671f6be4c5d5ccf24ab4c03474d39362197f248b82638fa",
    "module": "Node tests pass fixture arguments to child processes and read a CI flag. They define no CLI options."
  },
  {
    "path": "website/page.js",
    "sha256": "c86f9bf6fdc0f9fbdd100ac1897d0ac7c8de35be515740c3dba1ec207e1ed24f",
    "module": "The website builder imports localized markup and passes the language directly to the renderer."
  },
  {
    "path": "website/public/navigation.js",
    "sha256": "89a514b194ee30db1b45d66c8d65affb88c1f88628ddc953c19029cadbeb487e",
    "module": "The page reads DOM controls, media queries and URL parameters for navigation in the browser."
  },
  {
    "path": "website/public/trace.js",
    "sha256": "9e78fb604f293df00ad95a66c4cb09f0f9e96e25a3c9f119820f18172fb391c0",
    "module": "The page controls trace playback with native browser events and the current location."
  },
  {
    "path": "website/public/copy.js",
    "sha256": "2cd0aa024409b20a8e86277610dc2c17b15b791a6e3670722bcbe8c1d6a67ece",
    "browser": "The page loads this clipboard handler for command buttons. It copies displayed text without parsing it."
  },
  {
    "path": "website/public/motion.js",
    "sha256": "ea0621d91cd88341bb5e2c28deff40632478f54de4ed2a77e52c3eef29a87d21",
    "browser": "The page applies the saved theme and marks controls ready before paint. It reads no CLI arguments."
  },
  {
    "path": "Scripts/check_docstrings.py",
    "sha256": "21e6cd5544519a1d553d1a2435c10b6fe15e984358458874456a270848a5a408",
    "entries": [
      "check-docstrings"
    ],
    "pending": ""
  },
  {
    "path": "Scripts/documentation_report.py",
    "sha256": "ab76a845a9eeaddf061981950adafebfbe8241d389f2ad06af6e9a30cb09e045",
    "entries": [
      "check-docstrings",
      "python -B -m Scripts.documentation_report"
    ],
    "pending": ""
  }
]
"""
