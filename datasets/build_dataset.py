from datasets.aligned_coloradar import ColoRadarDataset as AlignedColoRadar

def get_dataset(config, mode, sampler=None):
    if config.dataset_name == 'AlignedColoRadar':
        if mode == 'train':
            dataset = AlignedColoRadar(
                root_dir=config.root_dir,
                config=config,
                radar_type=config.radar_type,
                loader_type='train'
                )
        elif mode == 'val':
            dataset = AlignedColoRadar(
                root_dir=config.root_dir,
                config=config,
                radar_type=config.radar_type,
                loader_type='val'
                )
        elif mode == 'test':
            dataset = AlignedColoRadar(
                root_dir=config.root_dir,
                config=config,
                radar_type=config.radar_type,
                loader_type='test'
                )  
    else:
        raise ValueError(f"Invalid dataset {config.dataset_name}")
    return dataset