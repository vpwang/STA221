import polars as pl
from Dataset import *
from Network import *
from Functions import *
from tqdm import tqdm
from sklearn.model_selection import KFold, StratifiedKFold
import argparse
import time
import json
import matplotlib.pyplot as plt


start_time = time.time()


np.random.seed(0)

parser = argparse.ArgumentParser()
parser.add_argument('--config_path', type=str, default="configs/pairwise.yaml")

args = parser.parse_args()
config = load_config_from_yaml(args.config_path)

os.environ["CUDA_VISIBLE_DEVICES"]=str(config.gpu_id)
os.system('mkdir oofs')

logger=CSVLogger(['epoch','train_loss','val_loss'],f'{config.log_dir}/{config.fold}.csv')

device = torch.device(f"cuda:{config.gpu_id}" if torch.cuda.is_available() else "cpu")

data=pl.read_csv(f"{config.input_dir}/{config.dataset}")

pl.Config.set_fmt_str_lengths(100)

print("before dropping duplicates data shape is:",data.shape)
data=data.unique(subset=["sequence_id", "experiment_type"]).sort(["sequence_id", "experiment_type"])
print("after dropping duplicates data shape is:",data.shape)

n_sequences_total=len(data)
seq_length=206

label_names=["reactivity_{:04d}".format(number+1) for number in range(seq_length)]
error_label_names=["reactivity_error_{:04d}".format(number+1) for number in range(seq_length)]

sequences=data['sequence'].to_list()
sequence_ids=data['sequence_id'].to_list()
labels = data[label_names].to_numpy().astype('float32').reshape(-1, 206, 1)
#print(labels[0])   #[batch,length,channel]
errors = data[error_label_names].to_numpy().astype('float32').reshape(-1, 206, 1)  #[batch,length,channel]
SN=data['signal_to_noise'].to_numpy().astype('float32').reshape(-1,1)
dataset_name = [name.replace('2A3','NULL').replace('DMS','NULL')
                for name in data['dataset_name'].to_list()]


data_dict = {
    'sequences': sequences,
    'sequence_ids': sequence_ids,
    'labels': labels,
    'errors': errors,
    'SN': SN,
}

kfold=StratifiedKFold(n_splits=config.nfolds,shuffle=True, random_state=0)
fold_indices={}
for i, (train_index, test_index) in enumerate(kfold.split(np.arange(len(data)),dataset_name)):
    fold_indices[i]=(train_index,test_index)


train_indices=fold_indices[config.fold][0]
val_indices=fold_indices[config.fold][1]
val_datasets_names = data[val_indices]['dataset_name'].to_list()

with open("oofs/val_dataset_names.p",'wb+') as f:
    pickle.dump(val_datasets_names,f)

del data

print(f"train shape: {train_indices.shape}")
print(f"val shape: {val_indices.shape}")

val_dataset_name=[dataset_name[i] for i in val_indices]


train_dataset=RNADataset(train_indices,data_dict,k=config.k,
                         flip=config.use_flip_aug)
train_loader=DataLoader(train_dataset,batch_size=config.batch_size,shuffle=True,
                        collate_fn=Custom_Collate_Obj(),num_workers=min(config.batch_size,16))

sample=train_dataset[0]



val_dataset=RNADataset(val_indices,data_dict,train=False,k=config.k)
val_loader=DataLoader(val_dataset,batch_size=config.test_batch_size,shuffle=False,
                        collate_fn=Custom_Collate_Obj(),num_workers=min(config.batch_size,16))



model=RibonanzaNet(config).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters in the model: {total_params}")

optimizer = torch.optim.Adam(model.parameters(),weight_decay=config.weight_decay, lr=config.learning_rate)

criterion=torch.nn.L1Loss(reduction='none')
val_criterion=torch.nn.L1Loss(reduction='none')

cos_epoch=int(config.epochs*0.75)-1
lr_schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,(config.epochs-cos_epoch)*len(train_loader)//config.gradient_accumulation_steps)
#lr_schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min', factor=0.1, threshold=1e-4, patience=3)

best_val_loss=np.inf
for epoch in range(config.epochs):

    model.train()
    tbar = tqdm(train_loader)
    total_loss=0

    for idx, batch in enumerate(tbar):

        src=batch['sequence'].to(device)
        masks=batch['masks'].bool().to(device)
        labels=batch['labels'].to(device)
        SN=batch['SN'].to(device)



        bs=len(labels)

        loss_masks=batch['loss_masks'].to(device)
        errors=batch['errors'].to(device)

        SN = (SN >= 1).view(-1, 1, 1)
        loss_masks=loss_masks*SN

        SN=batch['SN'].to(device)
        #print(f"Train src shape: {src.shape}")
        output=model(src, masks)
        batch_size=output.shape[0]
        output = output.reshape(batch_size, -1, 1)

        #print("labels shape", labels.shape)
        #print("output shape", output.shape)
        loss=criterion(output,labels)
        loss=loss[loss_masks]
        loss=loss.mean()

        (loss/config.gradient_accumulation_steps).backward()

        if (idx + 1) % config.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            if epoch > cos_epoch:
                lr_schedule.step()


        total_loss+=loss.item()
        tbar.set_description(f"Epoch {epoch + 1} Loss: {total_loss/(idx+1)}")


    train_loss=total_loss/(idx+1)
    if epoch==cos_epoch:
        torch.save(model.state_dict(),f"{config.output_dir}/model{config.fold}_pl_only.pt")
    torch.save(optimizer.state_dict(),f"{config.output_dir}/optimizer{config.fold}.pt")

    # validation loop
    model.eval()
    tbar = tqdm(val_loader)
    val_loss=0
    preds=[]
    gts=[]
    print("doing val")
    val_loss_masks=[]

    for idx,batch in enumerate(tbar):
        src=batch['sequence'].to(device)
        masks=batch['masks'].bool().to(device)
        labels=batch['labels'].to(device)
        bs=len(labels)
        loss_masks=batch['loss_masks'].to(device)
        src_flipped=src.clone()

        length=batch['length']
        for batch_idx in range(len(src)):
            src_flipped[batch_idx,:length[batch_idx]]=src_flipped[batch_idx,:length[batch_idx]].flip(0)


        with torch.no_grad():
            #print(f"Val src shape: {src.shape}")
            output=model(src, masks)
            output = output.reshape(bs, -1, 1)
            if config.use_flip_aug:
                flipped_output=model(src_flipped, masks)
                flipped_output = flipped_output.reshape(bs, -1, 1)
                for batch_idx in range(len(flipped_output)):
                    flipped_output[batch_idx,:length[batch_idx]]=flipped_output[batch_idx,:length[batch_idx]].flip(0)

                output=(flipped_output+output)/2
        loss=val_criterion(output,labels)[loss_masks]
        #print("src shape", src.shape)
        L=src.shape[1]
        to_pad=seq_length-L

        output=F.pad(output,(0,0,0,to_pad),value=0)
        print("output_shape", output.shape)
        labels=F.pad(labels,(0,0,0,to_pad),value=0)
        print("labels_shape", labels.shape)
        loss_masks=F.pad(loss_masks,(0,0,0,to_pad),value=0)

        preds.append(output.cpu())
        gts.append(labels.cpu())
        val_loss_masks.append(loss_masks.cpu())

        loss=loss.mean()
        val_loss+=loss.item()

        tbar.set_description(f"Epoch {epoch + 1} Val Loss: {val_loss/(idx+1)}")
    preds=torch.cat(preds)
    gts=torch.cat(gts)
    val_loss_masks=torch.cat(val_loss_masks)


    val_loss=val_criterion(preds[val_loss_masks],gts[val_loss_masks]).mean().item()

    #lr_schedule.step(val_loss)

    logger.log([epoch,train_loss,val_loss])

    if val_loss<best_val_loss:
        best_val_loss=val_loss
        torch.save(model.state_dict(),f"{config.output_dir}/{config.fold}.pt")
        data_dict = {
                        "preds": preds.cpu().numpy(),
                        "gts": gts.cpu().numpy(),
                        "val_loss_masks": val_loss_masks.cpu().numpy()
                    }
        with open(f"oofs/{config.fold}.pkl", "wb+") as file:
            pickle.dump(data_dict, file)


torch.save(model.state_dict(),f"{config.output_dir}/{config.fold}_lastepoch.pt")

end_time = time.time()
elapsed_time = end_time - start_time

with open("run_stats.json", 'w') as file:
        json.dump({'Total_execution_time': elapsed_time}, file, indent=4)