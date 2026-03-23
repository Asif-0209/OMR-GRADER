import cv2, numpy as np, csv, json, sys, argparse
from pathlib import Path

try:
    import fitz
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

CHOICES   = ['A','B','C','D']
ALPHA     = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
ID_LABELS = [1,3,4,5,6,7,8,9,0, 1,3,4,5,6,7,8,9,0, 1,3,4,5,6,7,8,9, 0]
MIN_DARK  = 80


def _group(positions, gap=4):
    if not positions: return []
    g=[positions[0]]; grps=[]
    for v in positions[1:]:
        if v-g[-1]<=gap: g.append(v)
        else: grps.append(int(np.mean(g))); g=[v]
    grps.append(int(np.mean(g)))
    return grps


def _scan_dark_lines(gray, axis, x1, x2, y1, y2, thresh=0.45, dark=80):
    hits = []
    if axis == 0:
        for y in range(y1, y2):
            if np.sum(gray[y,x1:x2] < dark) / (x2-x1) > thresh:
                hits.append(y)
    else:
        for x in range(x1, x2):
            if np.sum(gray[y1:y2,x] < dark) / (y2-y1) > thresh:
                hits.append(x)
    return _group(hits)


def analyse_template(template):
    gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    H, W = template.shape[:2]

    canny = cv2.Canny(cv2.GaussianBlur(gray,(5,5),1), 10, 70)
    contours,_ = cv2.findContours(canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    right_rows = []
    seen_y = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 1000: continue
        approx = cv2.approxPolyDP(c, 0.02*cv2.arcLength(c,True), True)
        if len(approx) != 4: continue
        x,y,w,h = cv2.boundingRect(c)
        M = cv2.moments(c)
        if M['m00']==0: continue
        cx=int(M['m10']/M['m00']); cy=int(M['m01']/M['m00'])
        if cx > W*0.65 and 3000 < area < 12000 and w > h*4:
            if not any(abs(cy-sy)<15 for sy in seen_y):
                right_rows.append((cy,x,y,w,h)); seen_y.append(cy)
    right_rows.sort(key=lambda r:r[0])

    # Bubble rows = gaps between consecutive label rows
    question_rows = []
    for i in range(len(right_rows) - 1):
        _, rx, ry, rw, rh = right_rows[i]
        _, _,  rny, _, _  = right_rows[i+1]
        gap_y1 = ry + rh + 1
        gap_y2 = rny - 1
        if gap_y2 - gap_y1 > 5:
            question_rows.append((rx, gap_y1, rw, gap_y2 - gap_y1))

    col_divs = _scan_dark_lines(gray, axis=1,
        x1=0, x2=int(W*0.20), y1=int(H*0.05), y2=int(H*0.90), thresh=0.55)
    left_cols = {}
    if len(col_divs) >= 4:
        left_cols = {
            'first': (col_divs[0]+1, col_divs[1]-1),
            'last':  (col_divs[1]+1, col_divs[2]-1),
            'id':    (col_divs[2]+1, col_divs[3]-1),
        }

    id_x1 = left_cols['id'][0] if left_cols else int(W*0.10)
    id_x2 = left_cols['id'][1] if left_cols else int(W*0.17)
    row_divs = _scan_dark_lines(gray, axis=0,
        x1=id_x1, x2=id_x2, y1=int(H*0.04), y2=int(H*0.90), thresh=0.45)
    left_rows = [(d[0]+1, d[1]-1)
                 for d in zip(row_divs, row_divs[1:])
                 if d[1]-d[0] <= 50]

    return {
        'right_rows':    question_rows,
        'left_rows':     left_rows,
        'left_cols':     left_cols,
        'n_questions':   len(question_rows),
        'img_size':      (W, H),
        'template_gray': gray,   # baseline for identity comparison
    }


def _reorder(pts):
    pts=pts.reshape((4,2)); new=np.zeros((4,1,2),np.int32)
    add=pts.sum(1); diff=np.diff(pts,axis=1)
    new[0]=pts[np.argmin(add)]; new[3]=pts[np.argmax(add)]
    new[1]=pts[np.argmin(diff)]; new[2]=pts[np.argmax(diff)]
    return new


def _is_phone_photo(img):
    h,w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return min(gray[:10,:].min(), gray[h-10:,:].min(),
               gray[:,:10].min(), gray[:,w-10:].min()) > 30


def align_image(img, layout):
    tw, th = layout['img_size']
    if _is_phone_photo(img):
        h,w = img.shape[:2]
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        canny = cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),10,70)
        conts,_ = cv2.findContours(canny,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        best_pts, best_area = None, 0
        for c in conts:
            area=cv2.contourArea(c)
            if area < h*w*0.25: continue
            approx=cv2.approxPolyDP(c,0.02*cv2.arcLength(c,True),True)
            if len(approx)==4 and area>best_area:
                best_area=area; best_pts=approx
        if best_pts is not None:
            pts1=np.float32(_reorder(best_pts))
            pts2=np.float32([[0,0],[tw,0],[0,th],[tw,th]])
            M=cv2.getPerspectiveTransform(pts1,pts2)
            return cv2.warpPerspective(img,M,(tw,th))
    ih,iw = img.shape[:2]
    if iw!=tw or ih!=th:
        img = cv2.resize(img,(tw,th))
    return img


def _dark(cell):
    if cell.size==0: return 0
    blur=cv2.GaussianBlur(cell,(3,3),0)
    th=cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV,11,2)
    return cv2.countNonZero(th)


def read_answers(gray, question_rows):
    answers=[]
    for x,y,w,h in question_rows:
        cw=w//5
        scores=[_dark(gray[y:y+h, x+(c+1)*cw:x+(c+2)*cw]) for c in range(4)]
        best=int(np.argmax(scores))
        answers.append(CHOICES[best] if scores[best]>=MIN_DARK else '?')
    return answers


def read_identity(gray, template_gray, left_rows, left_cols):
    """
    Compares student sheet against blank template to find filled bubbles.
    Filled bubble = cell with significantly more dark pixels than template baseline.

    Col 1 → biggest outlier = first initial  e.g. C
    Col 2 → biggest outlier = last  initial  e.g. D
    Col 3 → top 3 outliers  = ID digits      e.g. 635
    Result → student_id = CD635
    """
    def get_diffs(x1, x2):
        diffs = []
        for y1,y2 in left_rows:
            s = _dark(gray[y1:y2,          x1:x2])
            t = _dark(template_gray[y1:y2,  x1:x2])
            diffs.append(s - t)
        return np.array(diffs)

    def read_single(x1, x2, labels):
        diffs = get_diffs(x1, x2)
        best  = int(np.argmax(diffs))
        thr   = diffs.mean() + 1.0 * diffs.std()
        return labels[best] if diffs[best] > thr else '?'

    def read_id_digits(x1, x2):
        diffs = get_diffs(x1, x2)
        thr   = diffs.mean() + 1.5 * diffs.std()
        filled = sorted(
            [(diffs[i], ID_LABELS[i], i)
             for i in range(min(len(left_rows), len(ID_LABELS)))
             if diffs[i] > thr],
            key=lambda x: x[2]   # top-to-bottom = digit order
        )
        digits = [str(d) for _,d,_ in filled[:3]]
        return ''.join(digits) if digits else '?'

    n         = len(left_rows)
    first     = read_single(*left_cols.get('first',(0,1)), ALPHA[:n])
    last      = read_single(*left_cols.get('last', (0,1)), ALPHA[:n])
    id_digits = read_id_digits(*left_cols.get('id',(0,1)))
    return first, last, id_digits


def grade_sheet(img, layout):
    aligned       = align_image(img, layout)
    gray          = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    template_gray = layout['template_gray']
    answers = read_answers(gray, layout['right_rows'])
    first, last, id_digits = read_identity(
        gray, template_gray, layout['left_rows'], layout['left_cols'])
    return {
        'first':      first,
        'last':       last,
        'id_digit':   id_digits,
        'student_id': f"{first}{last}{id_digits}",
        'answers':    answers,
        'aligned':    aligned,
    }


def compute_score(answers, key):
    correct,markers=0,[]
    for a,k in zip(answers,key):
        if a==k:     correct+=1; markers.append('correct')
        elif a=='?': markers.append('blank')
        else:        markers.append('wrong')
    return round(correct/len(key)*100,1), correct, markers


def make_debug_img(aligned, layout, answers, key):
    dbg=aligned.copy()
    C={'A':(0,200,0),'B':(200,130,0),'C':(0,100,200),'D':(0,165,255)}
    for i,(x,y,w,h) in enumerate(layout['right_rows']):
        cw=w//5
        ans=answers[i] if i<len(answers) else '?'
        exp=key[i]     if i<len(key)     else '?'
        rc=(0,200,0) if ans==exp else (0,0,220)
        for c,ch in enumerate(['#','A','B','C','D']):
            x1=x+c*cw; x2=x+(c+1)*cw
            col=C.get(ch,(160,160,160))
            if ch==ans:
                cv2.rectangle(dbg,(x1,y),(x2,y+h),rc,-1)
            cv2.rectangle(dbg,(x1,y),(x2,y+h),col,1)
            cv2.putText(dbg,ch,(x1+2,y+h-3),cv2.FONT_HERSHEY_SIMPLEX,0.28,col,1)
        cv2.putText(dbg,f"Q{i+1}",(x-58,y+h//2+5),cv2.FONT_HERSHEY_SIMPLEX,0.38,rc,1)
        cv2.putText(dbg,ans,(x-24,y+h//2+5),cv2.FONT_HERSHEY_SIMPLEX,0.38,rc,1)
    return dbg


def pdf_to_images(path, dpi=150):
    if not PDF_SUPPORT: sys.exit("Install PyMuPDF: pip install pymupdf")
    doc=fitz.open(path); mat=fitz.Matrix(dpi/72,dpi/72); imgs=[]
    for page in doc:
        pix=page.get_pixmap(matrix=mat)
        arr=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)
        if pix.n==4: arr=cv2.cvtColor(arr,cv2.COLOR_RGBA2BGR)
        elif pix.n==1: arr=cv2.cvtColor(arr,cv2.COLOR_GRAY2BGR)
        imgs.append(arr)
    doc.close(); return imgs


def load_inputs(args):
    images,labels=[],[]
    if args.pdf:
        images=pdf_to_images(args.pdf)
        labels=[f"page_{i+1:03d}" for i in range(len(images))]
        print(f"Loaded PDF  : {len(images)} pages  '{args.pdf}'")
    elif args.image:
        img=cv2.imread(args.image)
        if img is None: sys.exit(f"Cannot read: {args.image}")
        images=[img]; labels=[Path(args.image).stem]
        print(f"Loaded image: '{args.image}'")
    elif args.folder:
        exts={'.png','.jpg','.jpeg','.bmp','.tiff','.tif'}
        paths=sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in exts)
        if not paths: sys.exit(f"No images in: {args.folder}")
        images=[cv2.imread(str(p)) for p in paths]
        labels=[p.stem for p in paths]
        print(f"Loaded folder: {len(images)} images  '{args.folder}'")
    return images, labels


def run(images, labels, key, layout,
        out_csv='results.csv', sum_csv='summary.csv',
        debug=False, debug_dir='.'):

    num_q=min(len(key),layout['n_questions'])
    key=key[:num_q]; rows=[]

    print(f"\n{'='*68}")
    print(f"  Questions : {layout['n_questions']} detected  |  using {num_q}")
    print(f"  Sheets    : {len(images)}")
    print(f"  Key       : {key}")
    print(f"{'='*68}\n")

    for i,(img,label) in enumerate(zip(images,labels)):
        try:
            r       = grade_sheet(img, layout)
            answers = (r['answers'] + ['?']*num_q)[:num_q]
            score, correct, markers = compute_score(answers, key)
            passed     = 'PASS' if score >= 60 else 'FAIL'
            name       = f"{r['first']}.{r['last']}"
            student_id = r['student_id']

            if debug:
                Path(debug_dir).mkdir(exist_ok=True)
                cv2.imwrite(str(Path(debug_dir)/f"debug_{label}.png"),
                            make_debug_img(r['aligned'],layout,answers,key))

            row = {'id':label,'name':name,'student_id':student_id,
                   'score':f"{score:.1f}%",'correct':correct,'total':num_q,
                   'pass_fail':passed,'status':'OK'}
            for q,(a,m) in enumerate(zip(answers,markers),1):
                row[f'Q{q}']=a; row[f'Q{q}_result']=m
            rows.append(row)

            q_line = '  '.join(
                f"Q{q+1}:{a}{'✓' if m=='correct' else('?' if m=='blank' else '✗')}"
                for q,(a,m) in enumerate(zip(answers,markers))
            )
            k_line = '  '.join(f"Q{q+1}:{k}" for q,k in enumerate(key))
            print(f"  [{i+1:3d}] {label:<18} {name:<6}  ID:{student_id:<12} "
                  f"{score:5.1f}%  ({correct}/{num_q})  {passed}")
            print(f"       Student : {q_line}")
            print(f"       Key     : {k_line}")

        except Exception as e:
            row={'id':label,'name':'?','student_id':'?','score':'ERROR',
                 'correct':0,'total':num_q,'pass_fail':'ERROR','status':str(e)}
            for q in range(1,num_q+1): row[f'Q{q}']='?'; row[f'Q{q}_result']='error'
            rows.append(row); print(f"  [{i+1:3d}] {label:<18} ERROR: {e}")

    print(f"\n{'='*68}")
    fn=['id','name','student_id','score','correct','total','pass_fail','status']
    for q in range(1,num_q+1): fn+=[f'Q{q}',f'Q{q}_result']
    with open(out_csv,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fn); w.writeheader(); w.writerows(rows)
    print(f"  Saved: {out_csv}")

    valid=[r for r in rows if r['status']=='OK']
    if valid:
        scores=[float(r['score'].replace('%','')) for r in valid]
        pc=sum(1 for r in valid if r['pass_fail']=='PASS')
        summary=[{'total':len(rows),'graded':len(valid),'errors':len(rows)-len(valid),
                  'average':f"{np.mean(scores):.1f}%",'highest':f"{max(scores):.1f}%",
                  'lowest':f"{min(scores):.1f}%",'pass':pc,'fail':len(valid)-pc,
                  'pass_rate':f"{pc/len(valid)*100:.1f}%"}]
        with open(sum_csv,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0].keys()))
            w.writeheader(); w.writerows(summary)
        print(f"  Saved: {sum_csv}")
        print(f"\n  Average : {np.mean(scores):.1f}%  "
              f"High : {max(scores):.1f}%  Low : {min(scores):.1f}%")
        print(f"  Pass    : {pc}/{len(valid)} ({pc/len(valid)*100:.1f}%)")
    print(f"{'='*68}\n")
    return rows


def main():
    p=argparse.ArgumentParser(description='OMR Grader')
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--pdf',    metavar='FILE')
    src.add_argument('--image',  metavar='FILE')
    src.add_argument('--folder', metavar='DIR')
    p.add_argument('--key',      metavar='FILE', required=True)
    p.add_argument('--template', metavar='FILE', default='template.png')
    p.add_argument('--out',      metavar='FILE', default='results.csv')
    p.add_argument('--summary',  metavar='FILE', default='summary.csv')
    p.add_argument('--debug',    action='store_true')
    p.add_argument('--debug-dir',metavar='DIR',  default='debug_output')
    args=p.parse_args()

    template=cv2.imread(args.template)
    if template is None: sys.exit(f"Cannot read template: {args.template}")
    print(f"Template  : '{args.template}' ({template.shape[1]}x{template.shape[0]})")

    layout=analyse_template(template)
    print(f"Detected  : {layout['n_questions']} question rows  |  "
          f"{len(layout['left_rows'])} left rows")
    if layout['n_questions']==0:
        sys.exit("No question rows found. Check template.png is the correct blank sheet.")

    with open(args.key,encoding='utf-8') as f: raw=json.load(f)
    key=raw if isinstance(raw,list) else raw.get('answers',raw)
    print(f"Key       : {key} ({len(key)} questions)")

    images,labels=load_inputs(args)
    if not images: sys.exit("No images to process.")

    run(images,labels,key,layout,args.out,args.summary,args.debug,args.debug_dir)

if __name__=='__main__': main()